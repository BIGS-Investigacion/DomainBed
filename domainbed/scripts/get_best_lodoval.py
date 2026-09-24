import argparse
import glob
import json

import pandas as pd


def load_records(input_paths):
    """Carga todos los registros jsonl de los paths/globs dados."""
    records = []
    for pattern in input_paths:
        for path in glob.glob(pattern, recursive=True):
            with open(path) as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        print(f"[WARN] No se pudo parsear una línea en {path}, se omite.")
                        continue
                    r["_source_file"] = path
                    records.append(r)
    return records


def build_lodo_dataframe(records, metric="acc"):
    """
    Convierte los registros leave-two-out en observaciones del protocolo LODO,
    para TODOS los posibles dominios de test (en vez de uno fijo).

    Cada registro tiene test_envs=[a, b]: dos dominios excluidos del
    entrenamiento. Ese único registro puede jugar dos roles distintos:

        rol 1: val=a, test=b
        rol 2: val=b, test=a

    Por eso, cada línea del jsonl genera DOS filas en el DataFrame (una por
    cada elección de dominio de test), reutilizando las mismas métricas
    env{a}_in_{metric} / env{b}_in_{metric} que ya están en el registro.

    trial_seed SÍ define el experimento (se mantiene como eje independiente).
    seed NO define el experimento (es metadata, no se usa para agrupar).
    """
    rows = []
    val_col = f"val_{metric}"
    test_col = f"test_{metric}"

    for r in records:
        args = r.get("args", {})
        test_envs = args.get("test_envs", [])

        if len(test_envs) != 2:
            continue

        a, b = test_envs
        for val_env, test_env in ((a, b), (b, a)):
            val_key = f"env{val_env}_in_{metric}"
            test_key = f"env{test_env}_in_{metric}"

            if val_key not in r or test_key not in r:
                continue

            rows.append({
                "dataset": args.get("dataset"),
                "algorithm": args.get("algorithm"),
                "model": args.get("model"),

                # seed NO define el experimento.
                "seed": args.get("seed"),

                # trial_seed SÍ define el experimento: cada trial_seed se
                # trata como un experimento independiente en todo el pipeline.
                "trial_seed": args.get("trial_seed"),

                "hparams_seed": args.get(
                    "hparams_seed", args.get("hparam_seed")
                ),
                "step": r.get("step"),

                "val_env": val_env,
                "test_env": test_env,

                val_col: r[val_key],
                test_col: r[test_key],

                "output_dir": args.get("output_dir"),
            })

    return pd.DataFrame(rows)


def select_best_step_per_run(df, metric="acc"):
    """
    Para cada run individual (dataset, algorithm, model, trial_seed,
    hparams_seed, val_env, test_env), se queda con la época que alcanza el
    máximo valor de la métrica de validación (selección tipo "oracle
    early-stopping" dentro del propio run).

    Esto colapsa el eje "step"/época, dejando un único punto (val, test) por
    cada combinación de run + hparams_seed + val_env.
    """
    val_col = f"val_{metric}"

    group_cols = [
        "dataset", "algorithm", "model",
        "trial_seed", "hparams_seed",
        "val_env", "test_env",
    ]

    idx = df.groupby(group_cols)[val_col].idxmax()
    best_step = df.loc[idx].reset_index(drop=True)
    best_step = best_step.rename(columns={"step": "best_step"})
    return best_step


def compute_hparam_selection(best_step_df, metric="acc"):
    """
    Selecciona, POR SEPARADO para cada (dataset, algorithm, model,
    trial_seed, test_env), el hparams_seed ganador.

    El score de cada hparams_seed es el promedio (sobre los val_env
    disponibles para ese test_env) del mejor valor de validación alcanzado
    en cualquiera de las épocas (ver select_best_step_per_run).

    Solo se comparan hparams_seed que tengan resultados para el conjunto
    COMPLETO de val_envs esperado para ese (trial_seed, test_env); si un
    hparams_seed tiene menos val_envs que otros, se descarta para mantener
    la comparación justa.
    """
    val_col = f"val_{metric}"
    mean_val_col = f"mean_{val_col}"
    std_val_col = f"std_{val_col}"

    config_cols = [
        "dataset", "algorithm", "model",
        "trial_seed", "test_env", "hparams_seed",
    ]
    group_keys = ["dataset", "algorithm", "model", "trial_seed", "test_env"]

    val_summary = (
        best_step_df.groupby(config_cols)
        .agg(**{
            mean_val_col: (val_col, "mean"),
            std_val_col: (val_col, "std"),
            "n_val_envs": ("val_env", "nunique"),
            "val_envs_used": ("val_env", lambda s: tuple(sorted(set(s)))),
        })
        .reset_index()
    )

    # Conjunto de val_envs "esperado" para cada (trial_seed, test_env): la
    # unión de val_envs vista entre todos los hparams_seed candidatos.
    expected = (
        val_summary
        .groupby(group_keys)["val_envs_used"]
        .apply(lambda s: tuple(sorted(set().union(*s))))
        .rename("expected_val_envs")
        .reset_index()
    )
    val_summary = val_summary.merge(expected, on=group_keys, how="left")

    val_summary = val_summary[
        val_summary["val_envs_used"] == val_summary["expected_val_envs"]
    ].drop(columns="expected_val_envs").copy()

    idx = val_summary.groupby(group_keys)[mean_val_col].idxmax()
    best = val_summary.loc[idx].reset_index(drop=True)
    return best, val_summary


def compute_test_results(best_step_df, best_hparams, metric="acc"):
    """
    Recupera, para cada (dataset, algorithm, model, trial_seed, test_env),
    los resultados de test correspondientes al hparams_seed ganador,
    promediando sobre los val_env que participaron en esa selección.

    Cada trial_seed queda completamente disgregado: no se mezcla con otros
    trial_seed en ningún punto del pipeline.
    """
    val_col = f"val_{metric}"
    test_col = f"test_{metric}"
    mean_val_col = f"mean_{val_col}"
    mean_test_col = f"mean_{test_col}"
    std_test_col = f"std_{test_col}"

    keys = ["dataset", "algorithm", "model", "trial_seed", "test_env", "hparams_seed"]
    group_keys = ["dataset", "algorithm", "model", "trial_seed", "test_env"]

    selected = best_step_df.merge(
        best_hparams[keys],
        on=keys,
        how="inner",
    )

    test_summary = (
        selected
        .groupby(group_keys)
        .agg(**{
            mean_test_col: (test_col, "mean"),
            std_test_col: (test_col, "std"),
            "n_test_runs": (test_col, "count"),
            "n_val_envs": ("val_env", "nunique"),
            "val_envs_used": ("val_env", lambda s: tuple(sorted(set(s)))),
            "best_steps_used": ("best_step", lambda s: tuple(sorted(set(s)))),
            "hparams_seed": ("hparams_seed", "first"),
        })
        .reset_index()
    )

    test_summary = test_summary.merge(
        best_hparams[group_keys + [mean_val_col]],
        on=group_keys,
        how="left",
    )

    return test_summary


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "inputs",
        nargs="+",
        help="Archivo(s) jsonl o patrón(es) glob"
    )

    parser.add_argument(
        "--metric",
        default="acc",
        help="Métrica a usar (default: acc)"
    )

    parser.add_argument(
        "--test-envs",
        type=int,
        nargs="*",
        default=None,
        help=(
            "Restringe la salida a estos dominios de test. "
            "Por default se calculan TODOS los dominios de test observados."
        ),
    )

    parser.add_argument(
        "--out",
        default=None,
        help="Ruta CSV opcional"
    )

    args = parser.parse_args()

    metric = args.metric
    val_col = f"val_{metric}"
    test_col = f"test_{metric}"
    mean_val_col = f"mean_{val_col}"
    std_val_col = f"std_{val_col}"
    mean_test_col = f"mean_{test_col}"
    std_test_col = f"std_{test_col}"

    # ---------------------------------------------------------
    # 1. Cargar registros
    # ---------------------------------------------------------

    records = load_records(args.inputs)

    if not records:
        print("No se encontraron registros.")
        return

    # ---------------------------------------------------------
    # 2. Convertir leave-two-out -> protocolo LODO, para TODOS los
    #    dominios de test posibles
    # ---------------------------------------------------------

    df = build_lodo_dataframe(records, metric=metric)

    if df.empty:
        print(
            "No se encontraron registros válidos para el protocolo LODO."
        )
        return

    if args.test_envs is not None:
        df = df[df["test_env"].isin(args.test_envs)].copy()
        if df.empty:
            print("No hay datos para los --test-envs solicitados.")
            return

    # ---------------------------------------------------------
    # 3. Por cada run, quedarse con la época que maximiza la métrica
    #    de validación (colapsa el eje step/época)
    # ---------------------------------------------------------

    best_step_df = select_best_step_per_run(df, metric=metric)

    # ---------------------------------------------------------
    # 4. Seleccionar hparams_seed usando SOLO validación, por separado
    #    para cada trial_seed y cada test_env
    # ---------------------------------------------------------

    best_hparams, val_summary = compute_hparam_selection(best_step_df, metric=metric)

    print(
        "\n=== Mejor hparams_seed por trial_seed y dominio de test "
        "(seleccionado SOLO con validación, máximo por época) ===\n"
    )

    cols = [
        "dataset",
        "algorithm",
        "model",
        "trial_seed",
        "test_env",
        "hparams_seed",
        mean_val_col,
        std_val_col,
        "n_val_envs",
        "val_envs_used",
    ]

    print(
        best_hparams[cols]
        .sort_values([
            "dataset",
            "algorithm",
            "model",
            "trial_seed",
            "test_env",
        ])
        .to_string(index=False)
    )

    # ---------------------------------------------------------
    # 5. Evaluar esa configuración en el/los dominio(s) de test,
    #    por separado para cada trial_seed
    # ---------------------------------------------------------

    test_summary = compute_test_results(
        best_step_df,
        best_hparams,
        metric=metric,
    )

    print(
        "\n=== Resultado final por trial_seed y dominio de test "
        "(cada trial_seed es un experimento independiente) ===\n"
    )

    cols_test = [
        "dataset",
        "algorithm",
        "model",
        "trial_seed",
        "test_env",
        "hparams_seed",
        mean_val_col,
        mean_test_col,
        std_test_col,
        "n_test_runs",
        "n_val_envs",
        "val_envs_used",
        "best_steps_used",
    ]

    test_summary_sorted = test_summary[cols_test].sort_values([
        "dataset",
        "algorithm",
        "model",
        "trial_seed",
        "test_env",
    ])

    print(test_summary_sorted.to_string(index=False))

    # ---------------------------------------------------------
    # 5b. Vista pivotada: dominios de test como columnas, para
    #     comparar rápido entre trial_seed
    # ---------------------------------------------------------

    pivot = test_summary.pivot_table(
        index=["dataset", "algorithm", "model", "trial_seed"],
        columns="test_env",
        values=mean_test_col,
    )
    pivot.columns = [f"test_env_{c}" for c in pivot.columns]
    pivot = pivot.reset_index()

    print(
        "\n=== Vista pivotada: mean_test_{metric} por dominio de test "
        "(columnas) y trial_seed (filas) ===\n".format(metric=metric)
    )
    print(pivot.to_string(index=False))

    # ---------------------------------------------------------
    # 6. Guardar
    # ---------------------------------------------------------

    if args.out:
        test_summary.to_csv(args.out, index=False)
        print(f"\nTabla guardada en {args.out}")


if __name__ == "__main__":
    main()