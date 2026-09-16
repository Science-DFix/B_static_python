#!/usr/bin/env python3
"""Porte de 0_link_samples.bash: cria links simbolicos numerados
sequencialmente (PTB_f48mf24_001.nc, _002.nc, ...) para cada
PTB_f48mf24.nc encontrado em output/{vdate}/, dentro do periodo pedido.

Datas sem PTB sao puladas sem deixar buraco na numeracao (mesma logica do
bash original: o indice so avanca quando um arquivo e de fato linkado).

Sem dependencia do da_advance_time.exe (WRFDA) -- aritmetica de datas via
datetime, igual aos scripts de pre-processamento (prep/).

ENTRADA = SAIDA DO PRE-PROCESSAMENTO: o diretorio onde este script procura
PTB_f48mf24.nc (RAW_SAMPLES_DIR) NAO e redefinido aqui -- e importado
diretamente de prep/run_prep_pipeline.py (constante OUTPUT_DIR), que e onde
o pre-processamento de fato escreve. Mudou o OUTPUT_DIR do pre-processamento?
So precisa editar isso em um lugar (prep/run_prep_pipeline.py); este script
(e os demais do treino) acompanham automaticamente.

ESTE SCRIPT E A FONTE CANONICA de DIR_GENB para todo o resto do treino
(1_run_vbal.py, 1b, 2a, 2b, 2c, 3, 4, 5, 6): eles importam DIR_GENB daqui
em vez de redefinir, para nunca dessincronizar (mesmo motivo do
RAW_SAMPLES_DIR acima). Trocar o experimento de area (produção real
GEN_B vs. uma area de teste GEN_B_PYTHON, por exemplo) e uma edicao so
aqui.

Uso:
    python3 0_link_samples.py --vdate-start YYYYMMDDHH --vdate-end YYYYMMDDHH
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "prep"))
from run_prep_pipeline import OUTPUT_DIR as PREP_OUTPUT_DIR  # noqa: E402

# ============================================================
# Caminhos fixos do ambiente JACI.
# RAW_SAMPLES_DIR vem do pre-processamento (ver docstring acima).
# DIR_GENB e a raiz de toda a area de treino deste experimento -- por
# enquanto isolada em GEN_B_PYTHON (nao mistura com a producao real em
# GEN_B/proc, que tem amostras/calibracoes de outras rodadas). Os demais
# scripts do treino importam DIR_GENB daqui.
# ============================================================
RAW_SAMPLES_DIR = PREP_OUTPUT_DIR
DIR_GENB = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/GEN_B_PYTHON"
SAMPLES_DIR = f"{DIR_GENB}/proc/samples"
SAMPLE_PREFIX = "PTB_f48mf24"

DATE_STEP_HOURS = 24
DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2025123100)")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--vdate-start", type=parse_date, required=True, help="YYYYMMDDHH")
    p.add_argument("--vdate-end", type=parse_date, required=True, help="YYYYMMDDHH")
    p.add_argument("--raw-samples-dir", default=RAW_SAMPLES_DIR,
                    help="Onde estao output/{vdate}/PTB_f48mf24.nc (default: BTRAIN_PREP/output real)")
    p.add_argument("--samples-dir", default=SAMPLES_DIR,
                    help="Onde criar os links numerados (default: GEN_B/proc/samples real)")
    p.add_argument("--sample-prefix", default=SAMPLE_PREFIX,
                    help=f"Prefixo do arquivo de amostra (default: {SAMPLE_PREFIX})")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.vdate_end < args.vdate_start:
        sys.exit("ERRO: --vdate-end deve ser >= --vdate-start")

    samples_dir = Path(args.samples_dir)
    samples_dir.mkdir(parents=True, exist_ok=True)

    # Limpa links de uma rodada anterior antes de relinkar -- sem isso, uma
    # rodada com periodo menor/diferente deixaria links antigos misturados
    # com os novos (o bash original tinha o mesmo problema: so sobrescrevia
    # com "ln -sf", nunca limpava; um "nsamp == NMEMBERS" no script seguinte
    # (1_run_vbal) passaria mesmo com amostras de origens/datas diferentes).
    old_links = sorted(samples_dir.glob(f"{args.sample_prefix}_*.nc"))
    if old_links:
        print(f"Limpando {len(old_links)} link(s) de uma rodada anterior em {samples_dir}...")
        for f in old_links:
            f.unlink()

    imem = 1
    vdate = args.vdate_start
    while vdate <= args.vdate_end:
        print(f"running for {vdate:%Y%m%d%H}")

        file_target = Path(args.raw_samples_dir) / f"{vdate:%Y%m%d%H}" / f"{args.sample_prefix}.nc"
        if file_target.is_file():
            member = f"{imem:03d}"
            link_path = samples_dir / f"{args.sample_prefix}_{member}.nc"
            if link_path.is_symlink() or link_path.exists():
                link_path.unlink()
            link_path.symlink_to(file_target)
            print(f"  linked: {args.sample_prefix}_{member}.nc -> {file_target}")
            imem += 1
        else:
            print(f"  skipping: {file_target} not found")

        vdate += timedelta(hours=DATE_STEP_HOURS)

    print()
    print(f"=== Total de amostras linkadas: {imem - 1} ===")
    print(f"Diretorio: {samples_dir}")
    for f in sorted(samples_dir.iterdir()):
        print(" ", f.name, "->", Path(f).resolve() if f.is_symlink() else "")


if __name__ == "__main__":
    main()
