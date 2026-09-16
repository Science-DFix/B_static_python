#!/usr/bin/env python3
"""Porte de prep/4_add_variables.bash: adiciona temperature, spechum
(derivadas do mpasout) e surface_pressure/uReconstructZonal/
uReconstructMeridional/relhum (copiadas direto) ao FULL_f<fhr>.nc gerado
pelo script 3.

Sem dependencia de NCO (ncap2/ncks) nem de arquivos temporarios -- le do
mpasout, calcula com numpy, escreve direto no FULL_f<fhr>.nc existente via
netCDF4 (append).

O periodo (idate-start/idate-end) e sempre passado explicitamente na linha
de comando -- deve ser o MESMO periodo usado no script 3 para o mesmo
experimento (script 4 depende dos FULL_f<fhr>.nc que o script 3 gerou para
essas mesmas datas de inicializacao).

HIDROMETEOROS (qc/qi/qr/qs/qg): o bash original NAO copiava esses campos
(nem eles, nem o proprio script 3, tocavam nisso) -- o vargroup2 do treino
(2b_run_hdiag_var_hydrometeors) sempre dependeu de uma pre-preparacao
externa que nao existe neste pipeline. Aqui viram uma OPCAO explicita
(--with-hydrometeors, default desligado, para nao mudar o comportamento
de producao existente): quando ligada, copia qc/qi/qr/qs/qg do mpasout
para o FULL_f<fhr>.nc igual aos outros campos 3D copiados direto. O script
5 (ncdiff) ja generaliza para "qualquer variavel em comum entre os dois
FULL" -- nao precisa de nenhuma mudanca para o PTB final ganhar os
hidrometeoros automaticamente quando essa opcao estiver ligada.

Uso:
    python3 4_add_variables.py <24|48> --idate-start YYYYMMDDHH --idate-end YYYYMMDDHH [--with-hydrometeors]
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
# ============================================================
DIR_WORK = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/BTRAIN_PREP"
DIR_PREV = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/PREV_MPAS"
OUTPUT_DIR = f"{DIR_WORK}/output"

IDATE_STEP_HOURS = 24
DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2025122900)")

# Variaveis copiadas diretamente do mpasout, sem transformacao (mesmo dtype da fonte).
COPY_VARS_3D = ["uReconstructZonal", "uReconstructMeridional", "relhum"]
COPY_VARS_2D = ["surface_pressure"]

# Hidrometeoros -- so copiados se --with-hydrometeors estiver ligado (ver docstring).
HYDROMETEOR_VARS = ["qc", "qi", "qr", "qs", "qg"]


def mpasout_path(idate: datetime, vdate: datetime) -> Path:
    return (
        Path(DIR_PREV)
        / idate.strftime("%Y%m%d%H")
        / f"mpasout.{vdate:%Y-%m-%d_%H}.00.00.nc"
    )


def _ensure_var(ds: netCDF4.Dataset, name: str, dtype: str, dims: tuple, data: np.ndarray) -> None:
    if name not in ds.variables:
        ds.createVariable(name, dtype, dims)
    ds.variables[name][:] = data


def add_variables(f_fcst: Path, full_path: Path, with_hydrometeors: bool) -> None:
    with netCDF4.Dataset(f_fcst, "r") as src:
        theta = src.variables["theta"][:]
        pressure_p = src.variables["pressure_p"][:]
        pressure_base = src.variables["pressure_base"][:]
        qv = src.variables["qv"][:]
        copied_3d = {name: src.variables[name][:] for name in COPY_VARS_3D}
        copied_2d = {name: src.variables[name][:] for name in COPY_VARS_2D}
        copied_hydro = {}
        if with_hydrometeors:
            missing = [v for v in HYDROMETEOR_VARS if v not in src.variables]
            if missing:
                sys.exit(f"ERRO: --with-hydrometeors ligado mas {f_fcst} nao tem: {', '.join(missing)}")
            copied_hydro = {name: src.variables[name][:] for name in HYDROMETEOR_VARS}

    # pressure total = pressure_p (perturbacao) + pressure_base (estado base);
    # mpasout nao tem 'pressure' diretamente.
    temperature = theta * ((pressure_p + pressure_base) / 100000.0) ** (2.0 / 7.0)
    spechum = qv / (1.0 + qv)

    with netCDF4.Dataset(full_path, "r+") as ds:
        _ensure_var(ds, "temperature", "f8", ("Time", "nCells", "nVertLevels"), temperature)
        _ensure_var(ds, "spechum", "f8", ("Time", "nCells", "nVertLevels"), spechum)
        for name, data in copied_3d.items():
            _ensure_var(ds, name, "f4", ("Time", "nCells", "nVertLevels"), data)
        for name, data in copied_2d.items():
            _ensure_var(ds, name, "f4", ("Time", "nCells"), data)
        for name, data in copied_hydro.items():
            _ensure_var(ds, name, "f4", ("Time", "nCells", "nVertLevels"), data)


def process_one(idate: datetime, fhr: int, with_hydrometeors: bool) -> bool:
    vdate = idate + timedelta(hours=fhr)
    print(f"    valid time (f{fhr}): {vdate:%Y%m%d%H}")

    f_fcst = mpasout_path(idate, vdate)
    if not f_fcst.exists():
        print(f"    AVISO: mpasout nao encontrado: {f_fcst}")
        return False

    full_path = Path(OUTPUT_DIR) / f"{vdate:%Y%m%d%H}" / f"FULL_f{fhr}.nc"
    if not full_path.exists():
        print(f"    AVISO: {full_path} nao encontrado -- rode o script 3 antes")
        return False

    add_variables(f_fcst, full_path, with_hydrometeors)
    print(f"    Concluido: {full_path}" + (" (com hidrometeoros)" if with_hydrometeors else ""))
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fhr", type=int, choices=[24, 48], help="Alcance de previsao (24 ou 48)")
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--idate-start", type=parse_date, required=True,
                    help="Mesma data usada no script 3 para este experimento (YYYYMMDDHH)")
    p.add_argument("--idate-end", type=parse_date, required=True,
                    help="Mesma data usada no script 3 para este experimento (YYYYMMDDHH)")
    p.add_argument("--with-hydrometeors", action="store_true",
                    help="Tambem copia qc/qi/qr/qs/qg do mpasout para o FULL_f<fhr>.nc "
                         "(default: desligado -- producao atual nao usa hidrometeoros). "
                         "Ligar isso e pre-requisito para o script de treino 2b rodar de verdade.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    global DIR_PREV, OUTPUT_DIR
    DIR_PREV = args.dir_prev
    OUTPUT_DIR = args.output_dir

    if args.idate_end < args.idate_start:
        sys.exit("ERRO: --idate-end deve ser >= --idate-start")

    icnt = 0
    idate = args.idate_start
    while idate <= args.idate_end:
        print(f"==> Rodada iniciada em: {idate:%Y%m%d%H}")
        if process_one(idate, args.fhr, args.with_hydrometeors):
            icnt += 1
        idate += timedelta(hours=IDATE_STEP_HOURS)

    print()
    print(f"=== Script 4 concluido: {icnt} arquivos FULL_f{args.fhr}.nc atualizados ===")


if __name__ == "__main__":
    main()
