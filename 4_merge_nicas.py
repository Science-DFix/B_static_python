#!/usr/bin/env python3
"""Porte de 4_merge_nicas_py.bash + merge_nicas.py: mescla os arquivos
mpas_nicas_local_*.nc / mpas_nicas_grids_local_*.nc / mpas_nicas.nc /
mpas.nicas_norm.nc / mpas.dirac_nicas.nc que o script 3 gerou SEPARADOS
por variavel (NICAS.split/<variavel>/...) num unico arquivo por rank em
NICAS.split/merge/, com um subgrupo por variavel -- e o formato que o
SO/dirac (scripts 5/6) esperam.

Diferente dos scripts anteriores: aqui NAO HA motor numerico nenhum, nem
antes nem depois -- e so reorganizacao de arquivos NetCDF (copia de
grupos/variaveis/dimensoes entre arquivos). A versao de producao ja tinha
isso em Python puro (merge_nicas.py, sem NCO/ncks) -- a versao mais antiga
na pasta de rascunhos do Diego (C:/.../runGenB/GB/proc/4_merge_nicas.bash)
ainda usava `ncks -A` + `ncatted` via bash; a producao ja tinha superado
isso. Aqui so juntei orquestracao (dirs/PBS/qsub) + a logica de merge num
arquivo so, sem mudar o algoritmo em si.

BUG SILENCIOSO CORRIGIDO (nao e regressao, e uma limpeza): o
merge_nicas.py de producao tinha BASE/MERGE_DIR/LIST_VARS como constantes
de modulo hardcoded (incluindo o caminho absoluto de producao
".../GEN_B/proc/NICAS.split") -- exatamente o tipo de duplicacao de
caminho que ja causou bugs reais neste porte (ver 0_link_samples.py). Aqui
tudo vem de DIR_GENB (fonte canonica) e argumentos, nunca hardcoded.

--ntasks e DETECTADO AUTOMATICAMENTE a partir dos nomes reais dos arquivos
mpas_nicas_local_<PAD>-*.nc em NICAS.split/<primeira variavel>/ (ver
mpas_common.detect_bump_pad) -- nao precisa mais bater manualmente com o
--ntasks usado em 3_run_nicas_split.py. Cada rodada pode usar 32/64/128/
512/... ranks sem qualquer mudanca de codigo aqui; so passe --ntasks
explicitamente se quiser FORCAR um valor (ex: para depurar).

HIDROMETEOROS: a versao de rascunho (SLURM antigo) incluia qc/qi/qr/qs/qg
em list_vars; a producao atual nao. Mesmo padrao ja usado em 2c/3: aqui
vira --include-hydrometeors, que so estende a lista de variaveis mescladas
-- precisa que o script 3 tenha rodado com a mesma flag (senao os
subdiretorios NICAS.split/qc/, etc. nao existem e o merge pula avisando).

Este script tem DOIS modos:
  - normal: prepara MERGE_DIR, escreve/submete run_merge.pbs (que chama
    este mesmo script de novo com --run-now).
  - --run-now: executa o merge de verdade (e o que o PBS roda). Pode
    tambem ser chamado direto, sem PBS, para rodar interativo/local.

Uso:
    python3 4_merge_nicas.py                          # prepara e submete via PBS
    python3 4_merge_nicas.py --run-now                 # roda o merge agora, direto (sem PBS)
    python3 4_merge_nicas.py --include-hydrometeors
"""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

from netCDF4 import Dataset

_HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(_HERE))
from mpas_common import detect_bump_pad  # noqa: E402


def _load_module(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, _HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_link_samples = _load_module("link_samples", "0_link_samples.py")
DIR_GENB = _link_samples.DIR_GENB

CORE_VARS = ["stream_function", "velocity_potential", "temperature", "spechum", "surface_pressure"]
HYDROMETEOR_VARS = ["qc", "qi", "qr", "qs", "qg"]

PBS_QUEUE = "pesqextra"
PBS_WALLTIME = "03:00:00"
PBS_JOBNAME = "NICASmerge"


# ============================================================
# Logica de merge (portada de merge_nicas.py, sem mudar o algoritmo --
# so parametrizada em vez de usar constantes de modulo hardcoded).
# ============================================================

def copy_all(src_grp, dst_grp) -> None:
    """Copia recursivamente atributos, dimensoes, variaveis e subgrupos."""
    for att in src_grp.ncattrs():
        try:
            dst_grp.setncattr(att, src_grp.getncattr(att))
        except Exception:
            pass

    for dim_name, dim in src_grp.dimensions.items():
        if dim_name not in dst_grp.dimensions:
            dst_grp.createDimension(dim_name, len(dim))

    for var_name, var in src_grp.variables.items():
        if var_name in dst_grp.variables:
            continue
        fill_value = getattr(var, "_FillValue", None)
        try:
            new_var = dst_grp.createVariable(
                var_name, var.datatype, var.dimensions, zlib=False, fill_value=fill_value
            )
            for att in var.ncattrs():
                if att == "_FillValue":
                    continue
                try:
                    new_var.setncattr(att, var.getncattr(att))
                except Exception:
                    pass
            new_var[:] = var[:]
        except Exception as e:
            print(f"      AVISO var {var_name}: {e}")

    for sub_name, sub_grp in src_grp.groups.items():
        dst_sub = dst_grp.groups[sub_name] if sub_name in dst_grp.groups else dst_grp.createGroup(sub_name)
        copy_all(sub_grp, dst_sub)


def merge_files(src_paths, dst_path: Path, verbose: bool = True) -> bool:
    """Para cada arquivo fonte (um por variavel), extrai o subgrupo raiz
    (nome = variavel) e o coloca no destino como subgrupo proprio."""
    if verbose:
        print(f"  -> {dst_path.name}")

    if dst_path.exists():
        dst_path.unlink()

    src_data = {}  # var_name -> src_path validado
    for src_path in src_paths:
        var_name = src_path.parent.name
        try:
            with Dataset(src_path, "r") as src:
                if var_name in src.groups:
                    src_data[var_name] = src_path
                    if verbose:
                        n_subs = len(src.groups[var_name].groups)
                        print(f"    OK {var_name} encontrado ({n_subs} subgrupos internos)")
                else:
                    print(f"    FALTA {var_name}: fonte tem groups={list(src.groups.keys())}")
        except Exception as e:
            print(f"    ERRO {var_name}: erro ao abrir ({e})")

    if not src_data:
        print("    ABORTANDO (nenhuma fonte valida)")
        return False

    with Dataset(dst_path, "w", format="NETCDF4") as dst:
        for var_name, src_path in src_data.items():
            with Dataset(src_path, "r") as src:
                src_grp = src.groups[var_name]
                dst_grp = dst.createGroup(var_name)
                copy_all(src_grp, dst_grp)
                if verbose:
                    print(f"    OK copiado {var_name} ({len(dst_grp.groups)} subgrupos internos)")

    with Dataset(dst_path, "r") as ds:
        subs = list(ds.groups.keys())
        if verbose:
            print(f"    Estrutura final: {subs}")
        if set(subs) != set(src_data.keys()):
            print(f"    AVISO divergencia: esperava {list(src_data.keys())}, achei {subs}")

    if verbose:
        print(f"    Tamanho: {dst_path.stat().st_size / 1024**2:.2f} MB")
    return True


def merge_rank(rank_str: str, base: Path, merge_dir: Path, list_vars, nlocal_pad: str) -> None:
    if rank_str == "global":
        filename = "mpas_nicas.nc"
        srcs = [base / var / filename for var in list_vars]
        if all(s.is_file() for s in srcs):
            merge_files(srcs, merge_dir / filename)
        else:
            print(f"  Pulando {filename} (fontes ausentes)")
    else:
        for prefix in ("mpas_nicas_local", "mpas_nicas_grids_local"):
            filename = f"{prefix}_{nlocal_pad}-{rank_str}.nc"
            srcs = [base / var / filename for var in list_vars]
            if not all(s.is_file() for s in srcs):
                print(f"  Pulando {filename} (fontes ausentes)")
                continue
            merge_files(srcs, merge_dir / filename)


def merge_diagnostics_file(diag_name: str, base: Path, merge_dir: Path, list_vars) -> bool:
    print(f"\n--- Diagnostico: {diag_name} ---")

    srcs = [base / var / diag_name for var in list_vars]
    if not all(s.is_file() for s in srcs):
        missing = [s.parent.name for s in srcs if not s.is_file()]
        print(f"  Pulando {diag_name}: fontes ausentes ({missing})")
        return False

    dst = merge_dir / diag_name
    print(f"  -> {diag_name}")
    if dst.exists():
        dst.unlink()

    first_src = srcs[0]
    with Dataset(first_src, "r") as src, Dataset(dst, "w", format="NETCDF4") as dst_ds:
        for att in src.ncattrs():
            try:
                dst_ds.setncattr(att, src.getncattr(att))
            except Exception:
                pass
        for dim_name, dim in src.dimensions.items():
            dst_ds.createDimension(dim_name, len(dim))

    for src_path in srcs:
        var_name = src_path.parent.name
        try:
            with Dataset(src_path, "r") as src, Dataset(dst, "a") as dst_ds:
                if var_name not in src.variables:
                    print(f"    FALTA {var_name}: variavel top-level ausente na fonte "
                          f"(vars disponiveis: {list(src.variables.keys())})")
                    continue
                src_var = src.variables[var_name]
                fill_value = getattr(src_var, "_FillValue", None)
                new_var = dst_ds.createVariable(
                    var_name, src_var.datatype, src_var.dimensions, zlib=False, fill_value=fill_value
                )
                for att in src_var.ncattrs():
                    if att == "_FillValue":
                        continue
                    try:
                        new_var.setncattr(att, src_var.getncattr(att))
                    except Exception:
                        pass
                new_var[:] = src_var[:]
                print(f"    OK {var_name}: adicionada {src_var.shape}")
        except Exception as e:
            print(f"    ERRO {var_name}: {e}")

    with Dataset(dst, "r") as ds:
        vars_ = set(ds.variables.keys())
        esperado = set(list_vars)
        if vars_ == esperado:
            print(f"    OK todas as {len(esperado)} vars presentes")
        else:
            if esperado - vars_:
                print(f"    AVISO faltam: {esperado - vars_}")
            if vars_ - esperado:
                print(f"    AVISO extras: {vars_ - esperado}")

    print(f"    Tamanho: {dst.stat().st_size / 1024**2:.2f} MB")
    return True


def merge_diagnostics(base: Path, merge_dir: Path, list_vars) -> None:
    for diag in ("mpas.nicas_norm.nc", "mpas.dirac_nicas.nc"):
        merge_diagnostics_file(diag, base, merge_dir, list_vars)


def validate_merge(merge_dir: Path, list_vars, ntasks: int) -> None:
    nlocal_pad = f"{ntasks:06d}"
    check_files = [
        "mpas_nicas.nc",
        f"mpas_nicas_local_{nlocal_pad}-000001.nc",
        f"mpas_nicas_local_{nlocal_pad}-{ntasks:06d}.nc",
        f"mpas_nicas_grids_local_{nlocal_pad}-000001.nc",
        f"mpas_nicas_grids_local_{nlocal_pad}-{ntasks:06d}.nc",
    ]
    print("\n=== VALIDACAO ===")
    ok, fail = 0, 0
    for name in check_files:
        f = merge_dir / name
        if not f.is_file():
            print(f"  X {name}: AUSENTE")
            fail += 1
            continue
        sz = f.stat().st_size
        try:
            with Dataset(f, "r") as ds:
                n_subs = len(ds.groups)
        except Exception:
            n_subs = -1
        if n_subs == len(list_vars):
            print(f"  OK {name}: {sz} bytes, {n_subs} subgrupos")
            ok += 1
        else:
            print(f"  X {name}: {sz} bytes, subgrupos={n_subs} (esperado {len(list_vars)})")
            fail += 1
    print(f"=== TOTAL: {ok} OK, {fail} falhas ===")

    total_files = len(list(merge_dir.glob("mpas_nicas*.nc")))
    expected = 2 * ntasks + 1  # local + grids por rank, + global
    print(f"=== Total de arquivos mpas_nicas*.nc: {total_files} (esperado: {expected}) ===")


def run_merge_all(base: Path, merge_dir: Path, list_vars, ntasks: int) -> None:
    nlocal_pad = f"{ntasks:06d}"
    merge_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, ntasks + 1):
        print(f"\n--- Rank {i:06d} ---")
        merge_rank(f"{i:06d}", base, merge_dir, list_vars, nlocal_pad)
    print("\n--- Global ---")
    merge_rank("global", base, merge_dir, list_vars, nlocal_pad)
    merge_diagnostics(base, merge_dir, list_vars)
    validate_merge(merge_dir, list_vars, ntasks)


# ============================================================
# Orquestracao (PBS/qsub) -- so entra em jogo quando NAO e --run-now.
# ============================================================

def build_pbs_script(merge_dir: str, queue: str, walltime: str, jobname: str,
                      env_script: str, this_script: str, extra_args: str) -> str:
    return f"""#!/bin/bash
#PBS -S /bin/bash
#PBS -q {queue}
#PBS -l select=1:ncpus=1
#PBS -l walltime={walltime}
#PBS -N {jobname}
#PBS -j oe
#PBS -o {merge_dir}/merge_job.out

source {env_script}

cd {merge_dir} || exit 1

echo "=== INICIO: $(date) ==="
echo "Node: $(hostname)"
python3 -c "import netCDF4; print('netCDF4:', netCDF4.__version__)"
echo ""

SECONDS=0
python3 {this_script} --run-now {extra_args}

echo ""
echo "=== TEMPO TOTAL: ${{SECONDS}}s ==="
echo "=== FIM: $(date) ==="
"""


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir-genb", default=DIR_GENB)
    p.add_argument("--include-hydrometeors", action="store_true",
                    help="Tambem mescla qc/qi/qr/qs/qg -- exige que 3_run_nicas_split.py "
                         "tenha rodado com --include-hydrometeors.")
    p.add_argument("--ntasks", type=int, default=None,
                    help="Numero de ranks locais a mesclar. Se omitido, DETECTADO "
                         "AUTOMATICAMENTE a partir dos arquivos mpas_nicas_local_<PAD>-*.nc "
                         "ja presentes (funciona com qualquer numero de ranks, sem editar nada).")
    p.add_argument("--env-script", default=None,
                    help="Default: mesmo ENV_SCRIPT de prep/run_prep_pipeline.py")
    p.add_argument("--pbs-queue", default=PBS_QUEUE)
    p.add_argument("--pbs-walltime", default=PBS_WALLTIME)
    p.add_argument("--pbs-jobname", default=PBS_JOBNAME)
    p.add_argument("--run-now", action="store_true",
                    help="Executa o merge AGORA, direto (sem PBS) -- e o que o job PBS chama; "
                         "tambem pode ser usado interativamente para testar/depurar.")
    p.add_argument("--no-submit", action="store_true",
                    help="So prepara o diretorio/PBS, nao roda qsub (para inspecionar antes)")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    dir_proc = Path(args.dir_genb) / "proc"
    nicas_dir = dir_proc / "NICAS.split"
    merge_dir = nicas_dir / "merge"

    list_vars = list(CORE_VARS)
    if args.include_hydrometeors:
        list_vars += HYDROMETEOR_VARS

    if args.run_now:
        ntasks = args.ntasks
        if ntasks is None:
            pad = detect_bump_pad(nicas_dir / list_vars[0], "mpas_nicas_local")
            ntasks = int(pad)
            print(f"--ntasks nao informado: detectado automaticamente = {ntasks} "
                  f"(a partir de {nicas_dir / list_vars[0]})")
        print("=" * 60)
        print("4) MERGE NICAS -- execucao direta")
        print("=" * 60)
        print(f"BASE       = {nicas_dir}")
        print(f"MERGE_DIR  = {merge_dir}")
        print(f"LIST_VARS  = {list_vars}")
        print(f"NTASKS     = {ntasks}")
        print()
        run_merge_all(nicas_dir, merge_dir, list_vars, ntasks)
        print("\nConcluido.")
        return

    env_script = args.env_script
    if env_script is None:
        sys.path.insert(0, str(_HERE / "prep"))
        from run_prep_pipeline import ENV_SCRIPT as PREP_ENV_SCRIPT
        env_script = PREP_ENV_SCRIPT

    print("=" * 60)
    print("4) MERGE NICAS")
    print("=" * 60)
    for label, val in [
        ("NICAS_DIR", nicas_dir), ("MERGE_DIR", merge_dir),
        ("LIST_VARS", " ".join(list_vars)),
        ("NTASKS", args.ntasks if args.ntasks is not None else "(auto-detectado no momento do merge)"),
    ]:
        print(f"{label:12s}= {val}")
    print()

    for var in list_vars:
        if not (nicas_dir / var).is_dir():
            sys.exit(f"ERRO: {nicas_dir / var} nao existe -- rode 3_run_nicas_split.py"
                      + (" --include-hydrometeors" if var in HYDROMETEOR_VARS else "") + " antes.")

    merge_dir.mkdir(parents=True, exist_ok=True)
    for f in merge_dir.glob("mpas_nicas*.nc"):
        f.unlink()
    for f in ("log_merge.log", "merge_job.out", "run_merge.pbs"):
        p = merge_dir / f
        if p.exists():
            p.unlink()

    extra_args = f"--dir-genb {args.dir_genb}"
    if args.ntasks is not None:
        extra_args += f" --ntasks {args.ntasks}"
    if args.include_hydrometeors:
        extra_args += " --include-hydrometeors"

    pbs_path = merge_dir / "run_merge.pbs"
    pbs_path.write_text(
        build_pbs_script(str(merge_dir), args.pbs_queue, args.pbs_walltime, args.pbs_jobname,
                          env_script, str(Path(__file__).resolve()), extra_args)
    )
    pbs_path.chmod(0o755)

    print("PBS preparado em:", pbs_path)

    if args.no_submit:
        print("(--no-submit ativo: PBS nao foi submetido)")
        print(f"Para rodar sem PBS: python3 {Path(__file__).name} --run-now {extra_args}")
        return

    result = subprocess.run(["qsub", "run_merge.pbs"], cwd=merge_dir, capture_output=True, text=True)
    if result.returncode != 0:
        sys.exit(f"ERRO ao submeter qsub: {result.stderr}")
    jobid = result.stdout.strip()
    (merge_dir / "job_id.txt").write_text(jobid + "\n")
    print(f"JOBID = {jobid}")
    print(f"Monitorar: qstat {jobid}")
    print(f"Log: {merge_dir}/merge_job.out")


if __name__ == "__main__":
    main()
