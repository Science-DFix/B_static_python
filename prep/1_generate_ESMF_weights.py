#!/usr/bin/env python3
"""Gera os pesos de interpolação ESMF (MPAS <-> lat/lon) usados no pré-processamento da B.

Porte de prep/1_generate_ESMF_weights.bash. Roda uma unica vez por malha/resolucao;
o resultado (bumploc de interpolacao) e reutilizado por todas as rodadas seguintes.
"""

import argparse
import subprocess
import sys
from pathlib import Path

import netCDF4
import numpy as np

# ============================================================
# Caminhos fixos do ambiente JACI (iguais aos scripts bash em producao).
# Nao mudam entre rodadas -- so mude aqui se o ambiente JACI mudar de fato.
# ============================================================
ENV_SCRIPT = "/p/projetos/satdas/diego_workdir/env_wrf_wps.bash"
MODULES = ["ncl/6.2.2", "esmf/8.8.0-cray-turin-par"]
DIR_WORK = "/p/projetos/satdas/diego_workdir/SOURCE/dataout/BTRAIN_PREP"
INVARIANT_DIR = "/p/projetos/satdas/diego_workdir/SOURCE/FILE_BASE/invariant"
ESMF_WEIGHTS_SUBDIR = "ESMF_weights"

# ============================================================
# Parametros que de fato mudam entre rodadas/experimentos.
# Defaults = o que ja esta em producao hoje (x1.163842 / 0.5 grau).
# ============================================================
DEFAULT_MESH_ID = "x1.163842"
DEFAULT_RES_DEG = 0.5
DEFAULT_INTERP_METHOD = "bilinear"


def _fmt(value: float) -> str:
    return f"{value:.10g}"


def is_single_precision(nc_path: Path, var_name: str = "latCell") -> bool:
    with netCDF4.Dataset(nc_path, "r") as ds:
        if var_name not in ds.variables:
            sys.exit(f"ERRO: variavel '{var_name}' nao encontrada em {nc_path}")
        return ds.variables[var_name].dtype == np.float32


def build_ncl_script(mesh_id: str, res_deg: float, interp_method: str, single_precision: bool) -> str:
    res_tag = _fmt(res_deg).replace(".", "p")
    corner_lat = 90.0 - res_deg / 2.0
    corner_lon = 180.0 - res_deg / 2.0

    dst_file_name = f"MPAS_{mesh_id}.nc"
    src_grid_name = f"SCRIP_latlon_{res_tag}.nc"
    dst_grid_name = f"ESMF_MPAS_{mesh_id}.nc"
    wgt_file1 = f"latlon_{res_tag}_to_MPAS_{mesh_id}_{interp_method}.nc"
    wgt_file2 = f"MPAS_{mesh_id}_to_latlon_{res_tag}_{interp_method}.nc"

    r2d_line = (
        "    r2d     = 180.0/(atan(1)*4.0)"
        if single_precision
        else "    r2d     = 180.0d0/(atan(1.d0)*4.d0)"
    )

    return f'''load "$NCARG_ROOT/lib/ncarg/nclscripts/esmf/ESMF_regridding.ncl"

begin
;---Input files
    srcFileName = "N/A" ; Not Needed
    dstFileName = "{dst_file_name}"

;---Interpolation method to use
    interpMethod = "{interp_method}"

;---Output (and, eventually, input) files
    srcGridName = "{src_grid_name}"
    dstGridName = "{dst_grid_name}"
    wgtFile1    = "{wgt_file1}" ; From latlon to MPAS
    wgtFile2    = "{wgt_file2}" ; From MPAS to latlon

    SKIP_TRI_SCRIP_GEN  = False
    SKIP_MPAS_ESMF_GEN  = False
    SKIP_WGT_GEN_1      = False
    SKIP_WGT_GEN_2      = False

    if(.not.SKIP_TRI_SCRIP_GEN) then
      Opt                = True
      Opt@ForceOverwrite = True
      Opt@PrintTimings   = True
      Opt@LLCorner       = (/ {_fmt(-corner_lat)}d0, {_fmt(-corner_lon)}d0 /)
      Opt@URCorner       = (/  {_fmt(corner_lat)}d0,  {_fmt(corner_lon)}d0 /)
      Opt@Title          = "Fixed lat/lon grid : {_fmt(res_deg)} degree"
      latlon_to_SCRIP(srcGridName,"{_fmt(res_deg)}deg",Opt)
      delete(Opt)
    end if

    dfile = addfile(dstFileName,"r")

{r2d_line}
    lonCell = dfile->lonCell
    latCell = dfile->latCell
    lonCell = lonCell*r2d
    latCell = latCell*r2d

    if(.not.SKIP_MPAS_ESMF_GEN) then
      Opt                = True
      Opt@ForceOverwrite = True
      Opt@PrintTimings   = True
      Opt@InputFileName  = dstFileName
      print("Converting MPAS to Unstructured ESMF convention file ...")
      unstructured_to_ESMF(dstGridName,latCell,lonCell,Opt)
      delete(Opt)
    end if

    if(.not.SKIP_WGT_GEN_1) then
      Opt                      = True
      Opt@InterpMethod         = interpMethod
      Opt@SrcESMF              = False
      Opt@DstESMF              = True
      Opt@ForceOverwrite       = True
      Opt@PrintTimings         = True
      Opt@Debug                = True
      Opt@Check                = True
      Opt@DstGridType          = "unstructured"
      print("Generating interpolation weights from latlon to MPAS grid ...")
      ESMF_regrid_gen_weights(srcGridName, dstGridName, wgtFile1, Opt)
    end if

    if(.not.SKIP_WGT_GEN_2) then
      Opt                      = True
      Opt@InterpMethod         = interpMethod
      Opt@SrcESMF              = True
      Opt@DstESMF              = False
      Opt@ForceOverwrite       = True
      Opt@PrintTimings         = True
      Opt@Debug                = True
      Opt@Check                = True
      Opt@DstGridType          = "unstructured"
      print("Generating interpolation weights from MPAS to latlon grid ...")
      ESMF_regrid_gen_weights(dstGridName, srcGridName, wgtFile2, Opt)
    end if

end
'''


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mesh-id", default=DEFAULT_MESH_ID,
                    help=f"Identificador da malha MPAS (default: {DEFAULT_MESH_ID})")
    p.add_argument("--invariant-file", default=None,
                    help="Caminho completo do arquivo invariant.nc "
                         "(default: <INVARIANT_DIR>/<mesh-id>.invariant.nc)")
    p.add_argument("--res-deg", type=float, default=DEFAULT_RES_DEG,
                    help=f"Resolucao da grade lat/lon auxiliar, em graus (default: {DEFAULT_RES_DEG})")
    p.add_argument("--interp-method", default=DEFAULT_INTERP_METHOD,
                    choices=["bilinear", "patch", "conserve", "neareststod"],
                    help=f"Metodo de interpolacao ESMF (default: {DEFAULT_INTERP_METHOD})")
    p.add_argument("--dir-work", default=DIR_WORK,
                    help="Diretorio de trabalho do pre-processamento (default: caminho JACI)")
    p.add_argument("--env-script", default=ENV_SCRIPT,
                    help="Script de ambiente a sourcear antes de rodar o ncl (modulos ncl/esmf)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    invariant_file = Path(args.invariant_file) if args.invariant_file else (
        Path(INVARIANT_DIR) / f"{args.mesh_id}.invariant.nc"
    )
    if not invariant_file.exists():
        sys.exit(f"ERRO: arquivo invariante nao encontrado: {invariant_file}")

    workdir = Path(args.dir_work) / ESMF_WEIGHTS_SUBDIR
    workdir.mkdir(parents=True, exist_ok=True)

    mpas_link = workdir / f"MPAS_{args.mesh_id}.nc"
    if mpas_link.is_symlink() or mpas_link.exists():
        mpas_link.unlink()
    mpas_link.symlink_to(invariant_file)
    print(f"Link criado: {mpas_link} -> {invariant_file}")

    single_precision = is_single_precision(mpas_link)
    print(f"isSinglePrecision = {int(single_precision)}")

    ncl_script = build_ncl_script(args.mesh_id, args.res_deg, args.interp_method, single_precision)
    ncl_path = workdir / "generateEsmfWeights.ncl"
    ncl_path.write_text(ncl_script)
    print(f"Script NCL escrito em: {ncl_path}")

    module_cmds = " && ".join(f"module load {m}" for m in MODULES)
    run_cmd = f"source {args.env_script} && {module_cmds} && cd {workdir} && ncl generateEsmfWeights.ncl"
    print("Executando NCL...")
    subprocess.run(["bash", "-c", run_cmd], check=True)

    print(f"\nPesos ESMF gerados em: {workdir}")
    print(f"  {workdir / f'latlon_{_fmt(args.res_deg).replace(chr(46), chr(112))}_to_MPAS_{args.mesh_id}_{args.interp_method}.nc'}")
    print(f"  {workdir / f'MPAS_{args.mesh_id}_to_latlon_{_fmt(args.res_deg).replace(chr(46), chr(112))}_{args.interp_method}.nc'}")


if __name__ == "__main__":
    main()
