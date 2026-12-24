"""El entrenamiento en Cloud Run (ML-61): el tope de gasto y lo que se le pide a gcloud."""

from __future__ import annotations

import os
import shutil
import subprocess
from datetime import UTC, datetime
from pathlib import Path

import pytest

from tools.cloudrun_gasto import spent_usd

RAIZ = Path(__file__).resolve().parent.parent
AHORA = datetime(2026, 12, 24, 3, 0, tzinfo=UTC)

GCLOUD_FALSO = """#!/usr/bin/env bash
printf '%s\\n' "$*" >>"$REGISTRO"
todo=$*
while [ $# -gt 1 ]; do [ "$1" != --args ] || printf '%s' "$2" >"$REGISTRO.args"; shift; done
case "$todo" in
*"executions list --job entrenar-gpu"*) printf '%s' "$EJECUCIONES" ;;
"storage cp - "*) cat >/dev/null ;;
esac
"""


def test_el_gasto_suma_lo_acabado_y_lo_que_sigue_en_marcha():
    filas = [
        "2026-12-24T01:00:00Z,2026-12-24T02:00:00Z,1.43\n",  # una hora
        "2026-12-24T02:30:00.5Z,,1.43\n",  # en marcha desde hace media hora
        ",,1.43\n",  # aún no ha empezado
        "\n",
    ]
    assert spent_usd(filas, AHORA) == pytest.approx(1.43 * 1.5, abs=1e-3)


@pytest.fixture
def lanzar(tmp_path: Path):
    if shutil.which("bash") is None or shutil.which("git") is None:
        pytest.skip("hacen falta bash y git")
    repo = tmp_path / "repo"
    (repo / "tools").mkdir(parents=True)
    for nombre in ("cloudrun.sh", "cloudrun_trabajo.sh", "cloudrun_gasto.py"):
        shutil.copy(RAIZ / "tools" / nombre, repo / "tools" / nombre)
    git = ["git", "-c", "user.name=x", "-c", "user.email=x@x", "-c", "commit.gpgsign=false"]
    for orden in (["init", "-q"], ["add", "."], ["commit", "-q", "-m", "x"]):
        subprocess.run([*git, *orden], cwd=repo, check=True)
    (tmp_path / "bin").mkdir()
    falso = tmp_path / "bin" / "gcloud"
    falso.write_text(GCLOUD_FALSO)
    falso.chmod(0o755)
    registro = tmp_path / "registro"

    def correr(*orden: str, ejecuciones: str = "", **entorno: str):
        registro.write_text("")
        r = subprocess.run(
            ["bash", "tools/cloudrun.sh", *orden],
            cwd=repo,
            capture_output=True,
            text=True,
            check=False,
            env={
                **os.environ,
                "PATH": f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}",
                "REGISTRO": str(registro),
                "EJECUCIONES": ejecuciones,
                "FAI_PROYECTO": "zero101",
                **entorno,
            },
        )
        return r, registro.read_text()

    correr.repo = repo
    return correr


def test_tres_tandas_piden_una_l4_sin_reintentos_y_una_detras_de_otra(lanzar):
    r, pedido = lanzar("entrenar", "players-v0", "v1", "3", "--lr", "0.002")
    assert r.returncode == 0, r.stderr
    (deploy,) = [x for x in pedido.splitlines() if x.startswith("run jobs deploy")]
    for trozo in (
        "--gpu 1 --gpu-type nvidia-l4 --no-gpu-zonal-redundancy",
        "--tasks 3 --task-timeout 3600s",
        "--max-retries 0 --parallelism 1",
        "--service-account entrenamiento@zero101.iam.gserviceaccount.com",
        "|trabajo|entrenar|players-v0|v1|2.4|--lr|0.002",
    ):
        assert trozo in deploy
    assert pedido.splitlines()[-1].startswith("run jobs execute entrenar-gpu")


def test_el_guion_llega_entero_al_contenedor(lanzar, tmp_path):
    """`--args` se separa como lo hace gcloud, y con eso se corre un trabajo de mentira."""
    r, _ = lanzar("entrenar", "players-v0", "v1", "1", "--lr", "0.002")
    assert r.returncode == 0, r.stderr
    crudo = (tmp_path / "registro.args").read_text()
    _, separador, resto = crudo.split("^", 2)
    opciones, guion, *argumentos = resto.split(separador)
    (tmp_path / "w" / "tools").mkdir(parents=True)
    (tmp_path / "w" / "tools" / "cloudrun_trabajo.sh").write_text('printf "%s\\n" "$@"\n')
    guion = guion.replace("tar -xzf", "true").replace("/w", str(tmp_path / "w"))
    salida = subprocess.run(
        ["bash", opciones, guion, *argumentos],
        capture_output=True,
        text=True,
        check=True,
        env={**os.environ, "COMMIT": "abc"},
    )
    assert salida.stdout.split() == ["entrenar", "players-v0", "v1", "0.8", "--lr", "0.002"]


def test_lo_que_puede_pasar_del_tope_no_se_lanza(lanzar):
    dos_horas = "2026-12-24T01:00:00Z,2026-12-24T03:00:00Z"
    r, pedido = lanzar("entrenar", "players-v0", "v1", "2", ejecuciones=dos_horas)
    assert r.returncode == 1
    assert "puede pasar del tope" in r.stderr
    assert "deploy" not in pedido
    assert "execute" not in pedido
    r, pedido = lanzar("entrenar", "players-v0", "v1", "1", ejecuciones=dos_horas)
    assert r.returncode == 0, r.stderr
    assert "run jobs execute" in pedido


def test_las_fotos_se_bajan_sin_gpu(lanzar):
    r, pedido = lanzar("datos", "v1")
    assert r.returncode == 0, r.stderr
    assert "--gpu" not in pedido
    assert "|trabajo|datos|v1" in pedido


def test_la_cuenta_solo_puede_usar_su_bucket(lanzar):
    r, pedido = lanzar("preparar")
    assert r.returncode == 0, r.stderr
    permisos = [x for x in pedido.splitlines() if "policy-binding" in x]
    assert len(permisos) == 1
    assert permisos[0].startswith(
        "storage buckets add-iam-policy-binding gs://zero101-entrenamiento"
    )
    assert "--public-access-prevention" in pedido


@pytest.mark.parametrize(
    ("orden", "mensaje"),
    [
        (("entrenar", "players-v0", "v1", "0"), "tandas"),
        (("entrenar", "Con Espacios", "v1", "1"), "no vale"),
        (("entrenar", "players-v0"), "uso:"),
        (("otra",), "uso:"),
    ],
)
def test_lo_que_no_vale_falla_antes_de_lanzar(lanzar, orden, mensaje):
    r, pedido = lanzar(*orden)
    assert r.returncode == 1
    assert mensaje in r.stderr
    assert "deploy" not in pedido


def test_con_cambios_sin_commit_no_se_lanza(lanzar):
    (lanzar.repo / "tools" / "cloudrun_gasto.py").open("a").write("\n# un cambio\n")
    r, pedido = lanzar("datos", "v1")
    assert r.returncode == 1
    assert "sin commit" in r.stderr
    assert "deploy" not in pedido


@pytest.mark.parametrize("script", ["cloudrun.sh", "cloudrun_trabajo.sh"])
def test_bash_lee_los_scripts(script):
    if shutil.which("bash") is None:
        pytest.skip("hace falta bash")
    subprocess.run(["bash", "-n", str(RAIZ / "tools" / script)], check=True)


def test_github_solo_lee_el_bucket_y_solo_desde_una_rama_de_este_repo(lanzar):
    r, pedido = lanzar("github")
    assert r.returncode == 0, r.stderr
    (puerta,) = [x for x in pedido.splitlines() if "providers create-oidc" in x]
    assert (
        "assertion.repository_id=='1377931320' && assertion.ref.startsWith('refs/heads/')" in puerta
    )
    permisos = [x for x in pedido.splitlines() if "add-iam-policy-binding" in x]
    assert len(permisos) == 1
    assert permisos[0].startswith(
        "storage buckets add-iam-policy-binding gs://zero101-entrenamiento"
    )
    assert "--role roles/storage.objectViewer" in permisos[0]
    assert permisos[0].endswith("attribute.repository_id/1377931320")


def test_apartar_las_fotos_de_medir_no_pide_gpu(lanzar):
    r, pedido = lanzar("medir", "v1")
    assert r.returncode == 0, r.stderr
    (deploy,) = [x for x in pedido.splitlines() if x.startswith("run jobs deploy")]
    assert "entrenar-datos" in deploy
    assert "|trabajo|medir|v1" in deploy
    assert "--gpu" not in deploy
