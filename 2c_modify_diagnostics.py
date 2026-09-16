#!/usr/bin/env python3
"""Porte de 2c_modify_diagnostics.bash: mescla os diagnosticos do
vargroup1 (stream_function/velocity_potential/temperature/spechum/
surface_pressure) com os do vargroup2 (hidrometeoros, se disponiveis) em
HDIAG_VAR/merge/, e aplica os ajustes manuais de sintonia (tuning) que o
bash delegava a tres scripts auxiliares -- todos agora inlinados aqui como
Python puro (numpy/netCDF4), SEM depender mais de SCRIPT_DIR/etc_modify_*.bash
nem de `module load nco`/`ncks` (o merge vira uma copia de variavel direto
via netCDF4, equivalente a `ncks -A -v`).

HISTORICO DESSA PORTAGEM (para nao perder contexto): o bash em producao
(GEN_B/2c_modify_diagnostics.bash) referenciava um `etc_modify_var.bash`
que NAO EXISTIA em nenhuma copia acessivel deste projeto -- so foi
encontrado numa pasta de rascunhos originais do Diego
(C:/Users/diego/Documents/runGenB/GB/proc/, montada aqui via /mnt/c/).
Essa MESMA pasta tambem revelou que o `etc_modify_cor.bash` de producao
tinha perdido um trecho: a versao original tambem escalava os
comprimentos de correlacao dos hidrometeoros (qc/qi/qr/qs/qg, *3), nao so
psi/chi (/2). Aqui as duas partes foram reunidas, mas a parte de
hidrometeoros em QUALQUER uma das duas etapas (cor e var) so roda se essas
variaveis estiverem de fato presentes no arquivo -- mesmo principio de
autodeteccao gracil usado em 2b_run_hdiag_var_hydrometeors.py, entao este
script funciona igual com --include-hydrometeors ligado ou desligado sem
precisar editar nada.

Os tres fatores de ajuste (historicamente hardcoded: /2.0, *3.0, /3.0) sao
parametros de linha de comando -- sao decisoes empiricas de sintonia da
Diego, nao constantes fixas do metodo.

ENV_SCRIPT nao e necessario aqui (nao ha submissao PBS -- e so
pos-processamento leve, roda local/interativo). DIR_GENB vem de
0_link_samples.py, mesma fonte canonica dos demais scripts de treino.

Uso:
    python3 2c_modify_diagnostics.py
    python3 2c_modify_diagnostics.py --include-hydrometeors
"""

import argparse
import importlib.util
import shutil
import sys
from pathlib import Path

import netCDF4
import numpy as np

_HERE = Path(__file__).resolve().parent


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")
DIR_GENB = _link_samples.DIR_GENB

HYDROMETEOR_VARS = ["qc", "qi", "qr", "qs", "qg"]
CORE_VARS = ["stream_function", "velocity_potential", "temperature", "spechum", "surface_pressure"]
COR_PSICHI_VARS = ["stream_function", "velocity_potential"]

COR_PSICHI_DIVISOR = 2.0
COR_HYDRO_MULTIPLIER = 3.0
VAR_DIVISOR = 3.0


def append_vars(src_path: Path, dst_path: Path, varnames) -> list:
    """Copia varnames de src para dst (criando dimensoes que faltarem),
    equivalente a `ncks -A -v var1,var2,... src dst`. So copia as que de
    fato existem em src; retorna a lista efetivamente copiada."""
    with netCDF4.Dataset(src_path, "r") as src, netCDF4.Dataset(dst_path, "r+") as dst:
        present = [v for v in varnames if v in src.variables]
        for vname in present:
            v = src.variables[vname]
            for dname in v.dimensions:
                if dname not in dst.dimensions:
                    sdim = src.dimensions[dname]
                    dst.createDimension(dname, None if sdim.isunlimited() else len(sdim))
            if vname in dst.variables:
                dst_var = dst.variables[vname]
            else:
                dst_var = dst.createVariable(vname, v.dtype, v.dimensions)
                for attr in v.ncattrs():
                    if not attr.startswith("_"):
                        dst_var.setncattr(attr, v.getncattr(attr))
            dst_var[:] = v[:]
        return present


def clip_negative_to_zero(path: Path, varnames) -> list:
    """dum[dum <= 0.0] = 0.0 -- so nas variaveis presentes."""
    with netCDF4.Dataset(path, "r+") as ds:
        present = [v for v in varnames if v in ds.variables]
        for vname in present:
            dum = ds.variables[vname][:]
            dum = np.where(dum <= 0.0, 0.0, dum)
            ds.variables[vname][:] = dum
        return present


def scale_vars(path: Path, varnames, factor: float) -> list:
    """dum = dum * factor -- so nas variaveis presentes (factor < 1 para
    dividir, > 1 para multiplicar; ambos os casos do bash original viram
    isso aqui)."""
    with netCDF4.Dataset(path, "r+") as ds:
        present = [v for v in varnames if v in ds.variables]
        for vname in present:
            ds.variables[vname][:] = ds.variables[vname][:] * factor
        return present


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--include-hydrometeors", action="store_true",
                    help="Mescla qc/qi/qr/qs/qg do vargroup2 nos arquivos do vargroup1 antes de "
                         "sintonizar (default: desligado -- vargroup2 so existe se 2b tiver rodado "
                         "de verdade, ver prep/4_add_variables.py --with-hydrometeors).")
    p.add_argument("--no-tune-hdiag", dest="tune_hdiag", action="store_false", default=True,
                    help="Desliga o ajuste dos comprimentos de correlacao (default: ligado).")
    p.add_argument("--no-tune-var", dest="tune_var", action="store_false", default=True,
                    help="Desliga o ajuste das variancias/desvios-padrao (default: ligado).")
    p.add_argument("--cor-psichi-divisor", type=float, default=COR_PSICHI_DIVISOR,
                    help=f"mpas.cor_rh.nc: stream_function/velocity_potential /= X (default {COR_PSICHI_DIVISOR})")
    p.add_argument("--cor-hydro-multiplier", type=float, default=COR_HYDRO_MULTIPLIER,
                    help=f"mpas.cor_rh.nc: qc/qi/qr/qs/qg *= X, se presentes (default {COR_HYDRO_MULTIPLIER})")
    p.add_argument("--var-divisor", type=float, default=VAR_DIVISOR,
                    help=f"mpas.stddev.nc: todas as variaveis presentes /= X (default {VAR_DIVISOR})")
    p.add_argument("--no-backup", dest="backup", action="store_false", default=True,
                    help="Nao criar copias *_org/*_w_missing_qx antes de sobrescrever.")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_proc = Path(args.dir_genb) / "proc"
    hdiag_var_dir = dir_proc / "HDIAG_VAR"
    vargroup1_dir = hdiag_var_dir / "vargroup1"
    vargroup2_dir = hdiag_var_dir / "vargroup2"
    workdir = hdiag_var_dir / "merge"

    print("=" * 47)
    print("2c) MODIFY DIAGNOSTICS")
    print("=" * 47)
    for label, val in [
        ("WORKDIR", workdir), ("VARGROUP1_DIR", vargroup1_dir), ("VARGROUP2_DIR", vargroup2_dir),
        ("include_hydrometeors", args.include_hydrometeors),
        ("tune_hdiag", args.tune_hdiag), ("tune_var", args.tune_var),
    ]:
        print(f"{label:22s}= {val}")
    print()

    required = [vargroup1_dir / f"mpas.{n}.nc" for n in ("cor_rh", "cor_rv", "stddev")]
    for f in required:
        if not f.exists():
            sys.exit(f"ERRO: arquivo obrigatorio nao encontrado: {f}\nExecute 2a_run_hdiag_var.py antes deste.")

    if args.include_hydrometeors:
        required2 = [vargroup2_dir / f"mpas.{n}.nc" for n in ("cor_rh", "cor_rv", "stddev")]
        for f in required2:
            if not f.exists():
                sys.exit(f"ERRO: --include-hydrometeors ligado, mas arquivo do vargroup2 nao "
                          f"encontrado: {f}\nExecute 2b_run_hdiag_var_hydrometeors.py antes deste.")

    workdir.mkdir(parents=True, exist_ok=True)

    # ---- limpeza de uma rodada anterior ----
    for pattern in ("mpas.cor_rh.nc*", "mpas.cor_rv.nc*", "mpas.stddev.nc*"):
        for f in workdir.glob(pattern):
            f.unlink()

    # ---- copiar arquivos base do vargroup1 ----
    cor_rh = workdir / "mpas.cor_rh.nc"
    cor_rv = workdir / "mpas.cor_rv.nc"
    stddev = workdir / "mpas.stddev.nc"
    for src, dst in zip(required, (cor_rh, cor_rv, stddev)):
        shutil.copyfile(src, dst)
    print("Arquivos base copiados de vargroup1:", cor_rh.name, cor_rv.name, stddev.name)
    print()

    # ---- merge hidrometeoros do vargroup2 ----
    if args.include_hydrometeors:
        for dst, name in ((cor_rh, "cor_rh"), (cor_rv, "cor_rv"), (stddev, "stddev")):
            src = vargroup2_dir / f"mpas.{name}.nc"
            merged = append_vars(src, dst, HYDROMETEOR_VARS)
            print(f"  {dst.name}: anexado de vargroup2 -> {merged}")
        print()

        # ---- corrigir missing values (negativos -> 0) nos hidrometeoros ----
        if args.backup:
            for f in (cor_rh, cor_rv, stddev):
                shutil.copyfile(f, f.with_name(f.name + "_w_missing_qx"))
        for f in (cor_rh, cor_rv, stddev):
            fixed = clip_negative_to_zero(f, HYDROMETEOR_VARS)
            print(f"  {f.name}: valores <=0 zerados em {fixed}")
        print()

    # ---- ajustar comprimentos de correlacao (cor_rh) ----
    if args.tune_hdiag:
        if args.backup:
            shutil.copyfile(cor_rh, cor_rh.with_name(cor_rh.name + "_org"))
        scaled_psichi = scale_vars(cor_rh, COR_PSICHI_VARS, 1.0 / args.cor_psichi_divisor)
        scaled_hydro = scale_vars(cor_rh, HYDROMETEOR_VARS, args.cor_hydro_multiplier)
        print(f"tune_hdiag: {cor_rh.name} -- {scaled_psichi} /= {args.cor_psichi_divisor}"
              + (f" ; {scaled_hydro} *= {args.cor_hydro_multiplier}" if scaled_hydro else ""))
        print()

    # ---- ajustar variancias/desvios-padrao (stddev) ----
    if args.tune_var:
        if args.backup:
            shutil.copyfile(stddev, stddev.with_name(stddev.name + "_org"))
        var_list = CORE_VARS + (HYDROMETEOR_VARS if args.include_hydrometeors else [])
        scaled_var = scale_vars(stddev, var_list, 1.0 / args.var_divisor)
        print(f"tune_var: {stddev.name} -- {scaled_var} /= {args.var_divisor}")
        print()

    print("=" * 47)
    print("2c FINALIZADO")
    print("=" * 47)
    print("Diretorio final:", workdir)
    print()
    print("Saidas principais:")
    print(f"  {cor_rh}")
    print(f"  {cor_rv}")
    print(f"  {stddev}")


if __name__ == "__main__":
    main()
