# MultiAgentDebateGPT

A Streamlit app in which 2–5 GPT-4 agents (OpenAI API) debate a topic, each with a configurable expertise and pro/con stance, over a configurable number of iterations.

> Inputs (including uploaded documents) are sent to the third-party model API named above. API keys belong in Streamlit secrets or environment variables and must never be committed.

Model calls go to `gpt-4` through LangChain. This app takes no file uploads; what gets sent is the topic, each agent's expertise and stance, and the debate so far.

Status: prototype (a single-file demo, `DebateGPT.py`).

## What it does

- Sidebar settings: debate topic, number of agents (2–5) and number of iterations (1–5).
- For each agent you set an expertise label and a stance (`pro` or `con`).
- Agents take turns: in each iteration every agent is called once, in order, through LangChain `ChatOpenAI` (`gpt-4`, temperature 0.7). Each call waits for the previous one to finish; nothing runs in parallel.
- Each agent's prompt asks for a 1–2 sentence argument for a technical postdoctoral audience, with evidence and sources where possible, and includes the full debate so far as JSON.
- Arguments appear on the page as they arrive. **Show Debate Log** displays the session's log as JSON, and **Clear Session** empties it.

## Quick start

Requires Python 3 (the dev container in `.devcontainer/` uses Python 3.11).

Create and activate a virtual environment.

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Install dependencies. The code uses the legacy import `langchain.schema`, which LangChain 1.0 removed, so pin LangChain below 1.0:

```bash
pip install -r requirements.txt "langchain<1.0" "langchain-openai<1.0"
```

Add your OpenAI API key to `.streamlit/secrets.toml` (do not commit this file). The app reads the key `openai_api_key`:

```toml
openai_api_key = "YOUR_OPENAI_API_KEY"
```

Run the app:

```bash
streamlit run DebateGPT.py
```

Set the topic and agents in the sidebar, then click **Start Debate**.

## How it works

`DebateGPT.py` builds one `ChatOpenAI` instance per agent. When you click **Start Debate**, `asyncio.run` runs the `debate_topic` coroutine. That coroutine loops over the iterations and, within each iteration, over the agents, and awaits each agent's `ainvoke` call before moving to the next agent. Each prompt includes the topic, the agent's stance and expertise, and the debate log so far, serialized with `json.dumps`. If a call fails, the error is logged and a placeholder such as `[Error: Issue with Agent 1]` is recorded in its place.

Each entry in the debate log looks like this (the argument text is whatever the model returns):

```json
{
  "agent": "Agent 1 (PRO, <expertise>)",
  "argument": "<model response>",
  "type": "individual"
}
```

## Status and limitations

- **Prototype.** No tests and no saved transcripts or screenshots in the repository.
- **Calls run one after another.** The code uses `async`/`await`, but each agent's call is awaited in turn, so a debate takes about as long as all the calls added together.
- **Prompts grow with the debate.** Every prompt contains the whole log so far, so later turns use more tokens. The largest setting (5 agents × 5 iterations) makes 25 `gpt-4` calls.
- **Unpinned dependencies.** `requirements.txt` does not pin versions. A fresh `pip install -r requirements.txt` now installs LangChain 1.x, which no longer has `langchain.schema`, so the app fails at import. Use the pinned install command above.
- **`asyncio` in `requirements.txt`.** `asyncio` is part of the Python standard library. The PyPI package of the same name is an old backport and does not need to be installed.
- **Unused client.** The script creates an `openai.OpenAI` client that it never uses. All model calls go through LangChain.
- **The model is hard-coded.** `gpt-4` and temperature 0.7 are set in `create_debate_agents`. Change them there to use another model.
- **No access control.** The app always uses the key from Streamlit secrets. If you deploy it publicly, every visitor's debates are charged to that key.
- Model output is not checked. Arguments, evidence and sources returned by the model may be wrong or made up.

## License

Released under the [MIT License](LICENSE).
