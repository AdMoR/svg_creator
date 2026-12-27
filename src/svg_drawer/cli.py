"""svgd CLI."""
from __future__ import annotations

import typer

from svg_drawer.common.config import load_config

app = typer.Typer(no_args_is_help=True, help="SVG Drawer pipeline")
seeds_app = typer.Typer(help="P1 seed curation")
mlflow_app = typer.Typer(help="MLflow setup")
app.add_typer(seeds_app, name="seeds")
app.add_typer(mlflow_app, name="mlflow")


@seeds_app.command("build")
def seeds_build(n_candidates: int = 1200, run_id: str = typer.Option(None), max_rows: int = typer.Option(None), exclude_run: str = typer.Option(None),
                shuffle_seed: int = typer.Option(None), config: str = typer.Option(None)):
    from svg_drawer.common.seeds.build import build_seeds

    build_seeds(load_config(config), n_candidates, run_id, max_rows, exclude_run, shuffle_seed)


@mlflow_app.command("init")
def mlflow_init(config: str = typer.Option(None)):
    from svg_drawer.common.tracking.mlflow_setup import init_mlflow

    print(init_mlflow(load_config(config)))


review_app = typer.Typer(help="Human review gates (MLflow labeling sessions)")
app.add_typer(review_app, name="review")


@review_app.command("create")
def review_create(gate: str, batch: str = typer.Option(...), n: int = 50, config: str = typer.Option(None)):
    from svg_drawer.common.tracking.review import create_review

    print(create_review(load_config(config), gate, batch, n))


@review_app.command("pull")
def review_pull(gate: str, batch: str = typer.Option(...), config: str = typer.Option(None)):
    from svg_drawer.common.tracking.review import pull_review

    print(pull_review(load_config(config), gate, batch))


@app.command("annotate")
def annotate(run: str = typer.Option(..., help="P1 run id"), limit: int = typer.Option(None), thinking: bool = False,
             run_id: str = typer.Option(None), backend: str = typer.Option("local", help="local (llama-server) or anthropic"),
             model: str = typer.Option(None), config: str = typer.Option(None)):
    from svg_drawer.generative_svg.teacher.annotate import run_annotation

    run_annotation(load_config(config), run, limit, thinking, run_id, backend, model)


@app.command("judge-negatives")
def judge_negatives(p2_run: str, p1b_run: str, out_run: str, backend: str = "anthropic", per_seed_v8: int = 2, limit: int = typer.Option(None),
                    config: str = typer.Option(None)):
    """Extra judge negatives V7 (random shapes) and V8 (other seed's base-model output); verifier = Claude Haiku or local teacher."""
    from svg_drawer.judge.data.negatives import build_negatives

    build_negatives(load_config(config), p2_run, p1b_run, out_run, backend, per_seed_v8, limit)


@app.command("sft-describe")
def sft_describe(p1_run: str = "sft", config: str = typer.Option(None)):
    """Haiku descriptions for the SFT seeds (API, no GPU)."""
    from svg_drawer.generative_svg.sft.describe import describe_seeds

    describe_seeds(load_config(config), p1_run)


@app.command("sft")
def sft(p1_run: str = "sft", epochs: int = 3, lr: float = 2e-4, r: int = 64, out_name: str = "sft_v1", max_steps: int = -1, data_file: str = typer.Option(None), n_train: int = typer.Option(None), n_val: int = 150, bs: int = 4, accum: int = 8, max_svg_tokens: int = 1400, init_model: str = typer.Option(None), keep_epochs: bool = False, resume_adapter: str = typer.Option(None), start_epoch: int = 0, config: str = typer.Option(None)):
    """SFT of the policy on description -> seed SVG (seeds disjoint from GRPO). Merged model in data/checkpoints/<out_name>/merged."""
    from svg_drawer.generative_svg.sft.train import train_sft

    print(train_sft(load_config(config), p1_run, epochs, lr, r, bs=bs, accum=accum, max_svg_tokens=max_svg_tokens, out_name=out_name, n_val=n_val, max_steps=max_steps, data_file=data_file, n_train=n_train, init_model=init_model, keep_epochs=keep_epochs, resume_adapter=resume_adapter, start_epoch=start_epoch))


@app.command("p1b")
def p1b(p2_run: str, run_id: str = typer.Option(...), n_samples: int = 2, adapter: str = typer.Option(None), config: str = typer.Option(None)):
    """Policy samples; base model unless --adapter (teacher OFF; needs vLLM)."""
    from svg_drawer.judge.data.p1b import sample_base

    sample_base(load_config(config), p2_run, run_id, n_samples, adapter)


@app.command("judge-data")
def judge_data(p1_run: str = typer.Option(...), p2_run: str = typer.Option(...), p1b_run: str = typer.Option(None),
               run_id: str = typer.Option(None), limit: int = typer.Option(None), config: str = typer.Option(None)):
    """P3: build judge pairs (teacher ON)."""
    from svg_drawer.judge.data.build import build_pairs

    build_pairs(load_config(config), p1_run, p2_run, p1b_run, run_id, limit)


@app.command("label-policy")
def label_policy_cmd(p2_run: str, p1b_run: str, out_run: str, config: str = typer.Option(None)):
    """Teacher-label policy samples -> on-policy V6 pairs (teacher ON)."""
    from svg_drawer.judge.data.label_policy import label_policy

    print(label_policy(load_config(config), p2_run, p1b_run, out_run))


@app.command("judge-train")
def judge_train(p3_run: str, epochs: int = 2, lr: float = 1e-4, out_name: str = "judge_v1", init_adapter: str = typer.Option(None), config: str = typer.Option(None)):
    """P4: LoRA SFT of the judge (teacher OFF)."""
    from svg_drawer.judge.pointwise.train import train_judge

    print(train_judge(load_config(config), p3_run, epochs, lr, out_name=out_name, init_adapter=init_adapter))


@app.command("grpo")
def grpo(p2_run: str, judge_adapter: str, lr: float = 1e-5, beta: float = 0.0, epochs: int = 3, controls: bool = False, max_steps: int = -1, group: int = 8, prompts_per_step: int = 8, text_penalty: float = 0.0, weighted: bool = False, config: str = typer.Option(None)):
    """P5: GRPO (teacher OFF; needs vLLM)."""
    from svg_drawer.generative_svg.rl.train_grpo import train

    train(load_config(config), p2_run, judge_adapter, lr, beta, epochs, group=group, prompts_per_step=prompts_per_step, controls=controls, max_steps=max_steps, text_penalty=text_penalty, weighted=weighted)


if __name__ == "__main__":
    app()
