# Multi-Agent System for Prescriptive Maintenance

An LLM planner coordinates specialized agents that load machine data, prepare it, model it, and turn the results into a ranked maintenance plan. A person approves, edits or rejects the plan, and every decision is logged.

This is the code for our paper in the *Journal of Manufacturing Systems* (2026): [Hybrid agentic AI and multi-agent systems in smart manufacturing](https://www.sciencedirect.com/science/article/pii/S0278612526000889).

## How it works

```
CSV dataset
   |
LLM planner (Gemini, a local model through Ollama, or a mock)
   |-- 1. Data loader agent      loads and inspects the data
   |-- 2. Preprocessing agent    feature analysis, encoding, scaling
   |-- 3. Analysis agent         classification, regression or anomaly detection
   |-- 4. Optimization agent     ranked maintenance recommendations
   |
Human review (approve, modify or reject) -> plan, report and audit log
```

- The planner picks one tool per step and must answer in JSON. Bad answers are retried, then handled by rules.
- When a model scores poorly, the system asks whether to try other models.
- Rules or a local small language model can make the routine choices, so the larger model is used only for planning.

## Try it without an API key

```bash
git clone https://github.com/tamoraji/smart_manufacturing_mas_code.git
cd smart_manufacturing_mas_code
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python main_llm.py --auto --planner-llm mock --dataset "data/Smart Manufacturing Maintenance Dataset/smart_maintenance_dataset.csv"
```

The mock planner follows a fixed order, so this shows the full pipeline and not LLM reasoning. `--auto` accepts every prompt; remove it to choose the data and review the plan yourself.

## Use a real LLM

Gemini (default). Put your key in `.env`:

```bash
echo "GEMINI_API_KEY=your_key" > .env
python main_llm.py
```

Local model through [Ollama](https://ollama.com):

```bash
ollama pull qwen3:4b
python main_llm.py --planner-llm ollama --planner-model qwen3:4b
```

Main options: `--dataset`, `--auto`, `--batch` (every CSV in `data/`), `--decision-llm`, `--decision-model`. Run `python main_llm.py --help` for the full list.

## Output

Each run writes to `logs/`: a workflow report, detailed results, the recommendations as CSV, and `hitl_audit.json` with every human decision.

## Data

The two included datasets are public and simulated (see `about.md` in each folder). Use them to see the workflow, not to judge model accuracy on a real plant.

## Limits

- Research code, not a production system
- The approval interface runs in the terminal; `--interface web` is a placeholder
- `crewai_implementation/` is an unfinished experiment

More detail: [usage guide](documentation/usage_guide.md), [architecture](documentation/architecture_and_workflow.md)

## Cite

Farahani, M. A., Khan, M. I., & Wuest, T. (2026). Hybrid agentic AI and multi-agent systems in smart manufacturing. *Journal of Manufacturing Systems*, 86, 612-623. https://www.sciencedirect.com/science/article/pii/S0278612526000889

## License

[MIT](LICENSE)
