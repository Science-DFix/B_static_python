#!/usr/bin/env python3
"""Porte de prep/5_ncdiff.bash: calcula PTB_f48mf24.nc = FULL_f48.nc - FULL_f24.nc
(metodo NMC -- diferenca entre duas previsoes de alcances diferentes validas
no mesmo instante) para todas as variaveis em comum entre os dois arquivos,
equivalente ao `ncdiff -O`.

Sem dependencia de NCO. Le os dois FULL_f<fhr>.nc (gerados pelos scripts 3+4)
e escreve o PTB via netCDF4/numpy.

Itera sobre vdate (valid time), nao idate -- para cada vdate, verifica se
tanto FULL_f24.nc quanto FULL_f48.nc existem (podem vir de rodadas/idate
diferentes, ver script 3) antes de calcular a diferenca.

O intervalo de vdate NAO e passado diretamente -- e CALCULADO a partir do
mesmo par --idate-start/--idate-end usado nos scripts 3 e 4, para o mesmo
experimento. Isso evita o problema do script bash original, onde o
intervalo de vdate do script 5 tinha que ser mantido sincronizado a mao com
o intervalo de idate dos scripts 3/4 (e um dia ficou dessincronizado).

Dado que FULL_f<fhr1>.nc cobre vdate em [idate_start+fhr1, idate_end+fhr1]
e FULL_f<fhr2>.nc cobre vdate em [idate_start+fhr2, idate_end+fhr2], com
fhr2 > fhr1, a intersecao (onde os dois arquivos existem, entao da para
diferenciar) e sempre:

    vdate_start = idate_start + fhr2   (o mais tardio dos dois inicios)
    vdate_end   = idate_end   + fhr1   (o mais cedo dos dois finais)

Uso:
    python3 5_ncdiff.py --idate-start YYYYMMDDHH --idate-end YYYYMMDDHH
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
OUTPUT_DIR = f"{DIR_WORK}/output"

VDATE_STEP_HOURS = 24
DATE_FMT = "%Y%m%d%H"

FHR1 = 24
FHR2 = 48


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2025122900)")


def ncdiff(f1: Path, f2: Path, fout: Path) -> None:
    """fout = f2 - f1 (equivalente a `ncdiff -O f2 f1 fout`), var a var."""
    with netCDF4.Dataset(f1, "r") as ds1, netCDF4.Dataset(f2, "r") as ds2:
        common_vars = [v for v in ds2.variables if v in ds1.variables]

        fout.parent.mkdir(parents=True, exist_ok=True)
        with netCDF4.Dataset(fout, "w", format="NETCDF4") as dsout:
            for dname, dim in ds2.dimensions.items():
                dsout.createDimension(dname, None if dim.isunlimited() else len(dim))

            for vname in common_vars:
                v1 = ds1.variables[vname]
                v2 = ds2.variables[vname]
                data = v2[:].astype(np.float64) - v1[:].astype(np.float64)
                var = dsout.createVariable(vname, v2.dtype, v2.dimensions)
                for attr in v2.ncattrs():
                    if not attr.startswith("_"):
                        var.setncattr(attr, v2.getncattr(attr))
                var[:] = data.astype(v2.dtype)


def process_one(vdate: datetime) -> bool:
    vdir = Path(OUTPUT_DIR) / f"{vdate:%Y%m%d%H}"
    f1 = vdir / f"FULL_f{FHR1}.nc"
    f2 = vdir / f"FULL_f{FHR2}.nc"
    fout = vdir / f"PTB_f{FHR2}mf{FHR1}.nc"

    if not (f1.is_file() and f2.is_file()):
        print(f"    AVISO: FULL_f{FHR1}.nc e/ou FULL_f{FHR2}.nc ausente em {vdate:%Y%m%d%H}/ -- pulando")
        return False

    print(f"  Calculando PTB: {vdate:%Y%m%d%H}")
    ncdiff(f1, f2, fout)
    print(f"  Gerado: {fout}")
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--fhr1", type=int, default=FHR1)
    p.add_argument("--fhr2", type=int, default=FHR2)
    p.add_argument("--idate-start", type=parse_date, required=True,
                    help="Mesma data usada nos scripts 3 e 4 para este experimento (YYYYMMDDHH)")
    p.add_argument("--idate-end", type=parse_date, required=True,
                    help="Mesma data usada nos scripts 3 e 4 para este experimento (YYYYMMDDHH)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    global OUTPUT_DIR, FHR1, FHR2
    OUTPUT_DIR = args.output_dir
    FHR1 = args.fhr1
    FHR2 = args.fhr2

    if args.idate_end < args.idate_start:
        sys.exit("ERRO: --idate-end deve ser >= --idate-start")
    if FHR2 <= FHR1:
        sys.exit("ERRO: --fhr2 deve ser maior que --fhr1")

    vdate_start = args.idate_start + timedelta(hours=FHR2)
    vdate_end = args.idate_end + timedelta(hours=FHR1)
    print(f"Intervalo de vdate calculado: {vdate_start:%Y%m%d%H} .. {vdate_end:%Y%m%d%H}")
    if vdate_end < vdate_start:
        print("AVISO: intervalo de idate curto demais para o par fhr1/fhr2 -- nenhum par possivel.")

    icnt = 0
    vdate = vdate_start
    while vdate <= vdate_end:
        print(f"==> valid time: {vdate:%Y%m%d%H}")
        if process_one(vdate):
            icnt += 1
        vdate += timedelta(hours=VDATE_STEP_HOURS)

    print()
    print(f"=== Script 5 concluido: {icnt} arquivos PTB gerados ===")
    if icnt == 0:
        print("Nenhum par FULL_f24/FULL_f48 encontrado. Rode os scripts 3 e 4 primeiro.")


if __name__ == "__main__":
    main()
