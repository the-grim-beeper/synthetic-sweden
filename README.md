# Synthetic Sweden

Generate statistically representative synthetic Swedish populations from SCB (Statistics Sweden) demographic data. Build focus panels for LLM-powered research simulations with real population distributions.

## What it does

1. **SCB API Client** - Fetches demographic data from Statistics Sweden's open API
2. **Population Generator** - Uses Iterative Proportional Fitting (IPF) to create synthetic individuals matching Swedish demographics
3. **Focus Panel Builder** - Creates stratified/quota samples for LLM context
4. **Web Demo** - Interactive UI with distribution charts and copyable LLM prompts

## Quick Start

```bash
pip install -r requirements.txt
uvicorn app.main:app --reload
```

Open http://localhost:8000 for the interactive demo.

## API

### `POST /api/generate`

```json
{
  "population_size": 50000,
  "panel_size": 20,
  "quotas": {
    "sex": {"M": 0.5, "F": 0.5},
    "age_group": {"18-29": 0.25, "30-44": 0.25, "45-64": 0.25, "65+": 0.25}
  },
  "use_scb_api": true,
  "task_description": "Discuss pension reform",
  "seed": 42
}
```

Returns panel members, population distribution summary, and a ready-to-use LLM prompt.

### `GET /api/health`

Health check endpoint.

## Demographic Attributes

| Attribute | Categories | Source |
|-----------|------------|--------|
| `age_group` | 18-29, 30-44, 45-64, 65+ | SCB population statistics |
| `sex` | M, F | SCB population statistics |
| `education` | compulsory, secondary, post_secondary | SCB UF0506 |
| `region_type` | metro, urban, rural | Municipality classification |
| `employment` | employed, unemployed, student, retired, other | SCB AM0207 |
| `income_quintile` | Q1-Q5 | SCB HE0110 |

## Deploy to Railway

[![Deploy on Railway](https://railway.com/button.svg)](https://railway.com/template)

The project includes a `Dockerfile` and `railway.json` for one-click Railway deployment. No environment variables required.

## License

MIT. SCB data is CC0 (public domain).
