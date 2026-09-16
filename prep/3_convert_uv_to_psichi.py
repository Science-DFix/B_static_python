#!/usr/bin/env python3
"""Porte de prep/3_convert_uv_to_psichi.bash: calcula stream_function e
velocity_potential a partir do vento (uReconstructZonal/Meridional) via
uv2sfvp (reimplementacao direta do NCL uv2sfvpf, ver spherepack_uv2sfvp.py).

Nao depende mais de NCL/ESMF em tempo de execucao -- so dos arquivos de
peso ja gerados pelo script 1 (1_generate_ESMF_weights.py, que continua
chamando NCL/ESMF de verdade). Tambem nao depende do da_advance_time.exe
(WRFDA); a aritmetica de datas e feita com datetime.

Mesma logica de pareamento idate/vdate do script original: para cada
rodada iniciada em `idate`, localiza o mpasout no alcance `fhr` (24 ou 48)
dentro do diretorio da propria rodada, calcula sf/vp, e escreve em
output/<vdate>/FULL_f<fhr>.nc -- igual ao bash, para que rodadas diarias
consecutivas (f48 de D e f24 de D+1) caiam na mesma pasta de vdate e
possam ser diferenciadas depois (script 5).

Uso:
    python3 3_convert_uv_to_psichi.py <24|48>
"""

import argparse
import sys
from datetime import datetime, timedelta
from pathlib import Path

import netCDF4
import numpy as np
import scipy.sparse as sp

from spherepack_uv2sfvp import uv2sfvp, build_basis

# ============================================================
# Caminhos fixos do ambiente JACI (iguais ao script bash em producao).
# ============================================================
DIR_WORK = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/BTRAIN_PREP"
DIR_PREV = "/lustre/projetos/satdas/diego_workdir/SOURCE/dataout/PREV_MPAS"
ESMF_WEIGHTS_DIR = f"{DIR_WORK}/ESMF_weights"
OUTPUT_DIR = f"{DIR_WORK}/output"

# ============================================================
# Parametros que de fato mudam entre rodadas/experimentos.
# Defaults = mesma malha/resolucao ja usada em producao (ver script 1).
# ============================================================
MESH_ID = "x1.163842"
LATLON_TAG = "0p5"          # 0.5 grau -- ver 1_generate_ESMF_weights.py
INTERP_METHOD = "bilinear"
NLAT, NLON = 360, 720        # grade cell-centered -89.75..89.75 / -179.75..179.75

IDATE_STEP_HOURS = 24
DATE_FMT = "%Y%m%d%H"


def parse_date(s: str) -> datetime:
    try:
        return datetime.strptime(s, DATE_FMT)
    except ValueError:
        sys.exit(f"ERRO: data invalida '{s}' (esperado YYYYMMDDHH, ex: 2025122900)")

# Raio "esferico" que o uv2sfvpf usa internamente (6371220.0, ja aplicado
# dentro de uv2sfvp) vs raio real do MPAS -- mesma correcao residual que
# o script bash original aplicava depois de chamar uv2sfvpf.
RATIO_EARTH_RADIUS = 6371229.0 / 6371220.0


def weight_paths(dir_esmf: str, mesh_id: str, latlon_tag: str, interp_method: str):
    m2l = f"{dir_esmf}/MPAS_{mesh_id}_to_latlon_{latlon_tag}_{interp_method}.nc"
    l2m = f"{dir_esmf}/latlon_{latlon_tag}_to_MPAS_{mesh_id}_{interp_method}.nc"
    return m2l, l2m


def load_weight(path: str) -> sp.csr_matrix:
    with netCDF4.Dataset(path, "r") as ds:
        row = ds.variables["row"][:].astype(np.int64) - 1
        col = ds.variables["col"][:].astype(np.int64) - 1
        S = ds.variables["S"][:].astype(np.float64)
        n_a = ds.dimensions["n_a"].size
        n_b = ds.dimensions["n_b"].size
    return sp.csr_matrix((S, (row, col)), shape=(n_b, n_a))


def mpasout_path(idate: datetime, vdate: datetime) -> Path:
    return (
        Path(DIR_PREV)
        / idate.strftime("%Y%m%d%H")
        / f"mpasout.{vdate.strftime('%Y-%m-%d_%H')}.00.00.nc"
    )


def write_full_file(path: Path, sf_mpas: np.ndarray, vp_mpas: np.ndarray, n_cells: int, n_levels: int) -> None:
    """sf_mpas, vp_mpas: shape (nCells, nVertLevels)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with netCDF4.Dataset(path, "w", format="NETCDF4") as ds:
        ds.createDimension("Time", None)
        ds.createDimension("nCells", n_cells)
        ds.createDimension("nVertLevels", n_levels)

        for name, data, long_name in [
            ("stream_function", sf_mpas, "stream function"),
            ("velocity_potential", vp_mpas, "velocity potential"),
        ]:
            var = ds.createVariable(name, "f4", ("Time", "nCells", "nVertLevels"))
            var.units = "m^2 s^(-1)"
            var.long_name = long_name
            var[0, :, :] = data.astype(np.float32)


def process_one(idate: datetime, fhr: int, W_m2l: sp.csr_matrix, W_l2m: sp.csr_matrix, basis) -> bool:
    vdate = idate + timedelta(hours=fhr)
    print(f"    valid time (f{fhr}): {vdate:%Y%m%d%H}")

    f_fcst = mpasout_path(idate, vdate)
    if not f_fcst.exists():
        print(f"    AVISO: mpasout nao encontrado: {f_fcst}")
        return False

    with netCDF4.Dataset(f_fcst, "r") as ds:
        u_mpas = ds.variables["uReconstructZonal"][0, :, :].astype(np.float64).T  # (nlev, nCells)
        v_mpas = ds.variables["uReconstructMeridional"][0, :, :].astype(np.float64).T
        n_cells = ds.dimensions["nCells"].size
        n_levels = ds.dimensions["nVertLevels"].size

    u_ll = (W_m2l @ u_mpas.T).T.reshape(n_levels, NLAT, NLON)
    v_ll = (W_m2l @ v_mpas.T).T.reshape(n_levels, NLAT, NLON)

    sf_ll, vp_ll = uv2sfvp(u_ll, v_ll, basis=basis)

    sf_ll_scaled = sf_ll * RATIO_EARTH_RADIUS
    vp_ll_scaled = -1.0 * vp_ll * RATIO_EARTH_RADIUS

    sf_mpas = (W_l2m @ sf_ll_scaled.reshape(n_levels, -1).T)  # (nCells, nlev)
    vp_mpas = (W_l2m @ vp_ll_scaled.reshape(n_levels, -1).T)

    out_path = Path(OUTPUT_DIR) / f"{vdate:%Y%m%d%H}" / f"FULL_f{fhr}.nc"
    write_full_file(out_path, sf_mpas, vp_mpas, n_cells, n_levels)
    print(f"    Concluido: {out_path}")
    return True


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fhr", type=int, choices=[24, 48], help="Alcance de previsao (24 ou 48)")
    p.add_argument("--mesh-id", default=MESH_ID)
    p.add_argument("--latlon-tag", default=LATLON_TAG)
    p.add_argument("--interp-method", default=INTERP_METHOD)
    p.add_argument("--esmf-weights-dir", default=ESMF_WEIGHTS_DIR)
    p.add_argument("--dir-prev", default=DIR_PREV)
    p.add_argument("--output-dir", default=OUTPUT_DIR)
    p.add_argument("--idate-start", type=parse_date, required=True,
                    help="Primeira data de inicializacao a processar, formato YYYYMMDDHH")
    p.add_argument("--idate-end", type=parse_date, required=True,
                    help="Ultima data de inicializacao a processar, formato YYYYMMDDHH")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    global DIR_PREV, OUTPUT_DIR
    DIR_PREV = args.dir_prev
    OUTPUT_DIR = args.output_dir

    if args.idate_end < args.idate_start:
        sys.exit("ERRO: --idate-end deve ser >= --idate-start")

    f_wgt1, f_wgt2 = weight_paths(
        args.esmf_weights_dir, args.mesh_id, args.latlon_tag, args.interp_method
    )
    for f in (f_wgt1, f_wgt2):
        if not Path(f).is_file():
            sys.exit(f"ERRO: peso nao encontrado: {f}")

    print("Carregando pesos ESMF...")
    W_m2l = load_weight(f_wgt1)
    W_l2m = load_weight(f_wgt2)

    print("Pre-calculando base espectral (pbar/vbar/wbar)...")
    basis = build_basis(NLAT, NLON)

    icnt = 0
    idate = args.idate_start
    while idate <= args.idate_end:
        print(f"==> Rodada iniciada em: {idate:%Y%m%d%H}")
        ok = process_one(idate, args.fhr, W_m2l, W_l2m, basis)
        if ok:
            icnt += 1
        idate += timedelta(hours=IDATE_STEP_HOURS)

    print()
    print(f"=== Script 3 concluido: {icnt} arquivos FULL_f{args.fhr}.nc gerados ===")


if __name__ == "__main__":
    main()
