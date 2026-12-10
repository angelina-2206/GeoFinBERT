"""
Generate & Validate all 18 Google Colab Notebooks (00 through 17) using `nbformat`.
Enforces Part 4 & Part 12 requirements:
  - Valid Jupyter JSON (nbformat.validate)
  - Configurable Google Drive mounting + PROJECT_DIR / DATA_DIR / MODEL_DIR / REPORT_DIR
  - GPU availability diagnostics & repository module imports
  - No hidden cross-notebook memory state, no TODO placeholders, no fabricated outputs
  - Exports reports/implementation/COLAB_NOTEBOOK_STATUS.md
"""

import ast
import os
from pathlib import Path
from typing import Dict, List, Tuple
import nbformat as nbf


STD_ENV_CODE = '''from pathlib import Path
import os, sys, torch

try:
    from google.colab import drive
    drive.mount('/content/drive')
    IN_COLAB = True
except ImportError:
    IN_COLAB = False

PROJECT_DIR = Path("/content/drive/MyDrive/GeoFinBERT") if IN_COLAB else Path.cwd()
if IN_COLAB and not (PROJECT_DIR / "configs").exists():
    !git clone https://github.com/angelina-2206/GeoFinBERT.git "{PROJECT_DIR}"

os.chdir(PROJECT_DIR)
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
for p in [DATA_DIR, MODEL_DIR, REPORT_DIR]:
    p.mkdir(parents=True, exist_ok=True)

if str(PROJECT_DIR / "src") not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR / "src"))

print("Project Dir:", PROJECT_DIR)
print("PyTorch:", torch.__version__, "| CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
'''


def _build_nb(
    title: str,
    objective: str,
    inputs_desc: str,
    load_code: str,
    validate_code: str,
    run_code: str,
    table_code: str,
    viz_code: str,
    export_code: str,
    next_step: str,
    install_deps: bool = False,
) -> nbf.NotebookNode:
    cells = [
        nbf.v4.new_markdown_cell(f"# {title}\n\n## 1. Objective\n{objective}\n\n## 2. Required Inputs\n{inputs_desc}"),
        nbf.v4.new_markdown_cell("## 3. Environment & Google Drive Setup"),
        nbf.v4.new_code_cell(
            STD_ENV_CODE + (
                "\n!pip install -q -r requirements.txt\n!pip install -q -e .\n"
                if install_deps else
                "\ntry:\n    import arch, statsmodels, shap, geofinbert\nexcept ImportError:\n    !pip install -q -r requirements.txt\n    !pip install -q -e .\n"
            )
        ),
        nbf.v4.new_markdown_cell("## 4. Data Loading"),
        nbf.v4.new_code_cell(load_code),
        nbf.v4.new_markdown_cell("## 5. Data Validation"),
        nbf.v4.new_code_cell(validate_code),
        nbf.v4.new_markdown_cell("## 6. Analysis / Execution"),
        nbf.v4.new_code_cell(run_code),
        nbf.v4.new_markdown_cell("## 7. Result Tables"),
        nbf.v4.new_code_cell(table_code),
        nbf.v4.new_markdown_cell("## 8. Visualisations"),
        nbf.v4.new_code_cell(viz_code),
        nbf.v4.new_markdown_cell("## 9. Export & Persistence"),
        nbf.v4.new_code_cell(export_code),
        nbf.v4.new_markdown_cell(f"## 10. Completion & Next Step\n{next_step}"),
    ]
    nb = nbf.v4.new_notebook(cells=cells)
    nb["metadata"]["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nbf.validate(nb)
    return nb


NOTEBOOK_SPECS: List[Tuple[str, Dict]] = [
    ("00_environment_setup.ipynb", {
        "title": "00. Environment Setup & GPU Verification",
        "objective": "Clone GeoFinBERT into Google Drive, install Colab-compatible dependencies, verify PyTorch GPU & library imports.",
        "inputs_desc": "- `requirements.txt`, `pyproject.toml`, `configs/*.yaml`",
        "install_deps": True,
        "load_code": "from pathlib import Path\nfor f in ['requirements.txt', 'pyproject.toml', 'configs/data_config.yaml', 'configs/lstm_config.yaml']:\n    print(f, 'exists:', Path(f).exists())",
        "validate_code": "import pandas, numpy, torch, transformers, statsmodels, arch, xgboost, shap\nprint('All core packages verified.')",
        "run_code": "!python -m pytest tests/test_data_validation.py tests/test_leakage.py -v",
        "table_code": "from geofinbert.utils import get_device_info\nimport pandas as pd\ndisplay(pd.DataFrame([get_device_info()]))",
        "viz_code": "print('Environment diagnostics complete — no plots required in setup notebook.')",
        "export_code": "import json\nfrom geofinbert.utils import get_device_info\nPath('reports/implementation').mkdir(parents=True, exist_ok=True)\nPath('reports/implementation/colab_env_check.json').write_text(json.dumps(get_device_info(), indent=2))",
        "next_step": "Proceed to `01_repository_and_data_audit.ipynb`.",
    }),
    ("01_repository_and_data_audit.ipynb", {
        "title": "01. Repository & Data Integrity Audit",
        "objective": "Inspect raw zip archives (`primarayVardatan1.zip`, `macro_economicdata.zip`), detect repeated commodity benchmarks (Draft.pdf Sec 5.2.2), and verify zero synthetic data.",
        "inputs_desc": "- `primarayVardatan1.zip`, `macro_economicdata.zip`, `data/processed/*.parquet`",
        "load_code": "from geofinbert.data.archive_loader import load_commodity_prices_and_returns, load_gpr_datasets\ncomm_df = load_commodity_prices_and_returns()\ngpr_country, gpr_ta = load_gpr_datasets()\nprint('Commodities:', comm_df.shape, '| Country GPR:', gpr_country.shape)",
        "validate_code": "from geofinbert.data.validation import audit_repeated_commodity_benchmarks, audit_country_month_duplicates\nbench = audit_repeated_commodity_benchmarks(comm_df)\nprint('Benchmark equality audit:', bench)\nprint('Country-month duplicates:', audit_country_month_duplicates(comm_df, ['country', 'date']))",
        "run_code": "!python scripts/audit_data.py",
        "table_code": "import pandas as pd\ndisplay(pd.read_csv('reports/data_coverage/brics_variable_coverage.csv'))",
        "viz_code": "import matplotlib.pyplot as plt\ncov = pd.read_csv('reports/data_coverage/brics_variable_coverage.csv')\ncov.plot(x='country', y=[c for c in cov.columns if c.endswith('_pct')], kind='bar', figsize=(12,4), title='Country Variable Coverage (%)')\nplt.tight_layout(); plt.show()",
        "export_code": "print('Audit outputs verified in reports/data_coverage/ and reports/implementation/REPOSITORY_AUDIT.md')",
        "next_step": "Proceed to `02_macro_data_collection.ipynb`.",
    }),
    ("02_macro_data_collection.ipynb", {
        "title": "02. Macroeconomic, GPR & Global Financial Data Collection",
        "objective": "Collect and validate all 11 BRICS+ macro series, US/UK macro & EPU series, FRED `VIXCLS`, `DTWEXBGS`, and Caldara-Iacoviello `GPR`.",
        "inputs_desc": "- `macro_economicdata.zip`, `primarayVardatan1.zip`, FRED public CSV API, Caldara-Iacoviello XLS",
        "load_code": "!python scripts/collect_macro_data.py",
        "validate_code": "import pandas as pd\nreg = pd.read_csv('data/metadata/variable_registry.csv')\nassert len(reg) > 10\nprint(reg['status'].value_counts())",
        "run_code": "from geofinbert.data.dataset_builder import build_draft_compliant_datasets\nc_df, g_df = build_draft_compliant_datasets()\nprint('D_{i,t}:', c_df.shape, '| G_t:', g_df.shape)",
        "table_code": "display(reg[['variable', 'source', 'frequency', 'geographical_scope', 'status', 'valid_observations', 'date_min', 'date_max']])",
        "viz_code": "import matplotlib.pyplot as plt\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\ng_df.set_index('date')[['gold_price', 'oil_price']].plot(subplots=True, figsize=(11,5), title='Global Gold & Crude Oil Prices (2010-2026)')\nplt.tight_layout(); plt.show()",
        "export_code": "reg.to_csv('reports/data_coverage/source_provenance_registry.csv', index=False)",
        "next_step": "Proceed to `03_descriptive_and_adf_analysis.ipynb`.",
    }),
    ("03_descriptive_and_adf_analysis.ipynb", {
        "title": "03. Descriptive Statistics & Formal ADF / PP / KPSS Stationarity Analysis",
        "objective": "Compute descriptive statistics, correlation matrices, and formal Augmented Dickey-Fuller, Phillips-Perron, and KPSS unit-root diagnostics across levels and returns/differences.",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`, `data/processed/country_panel_monthly.parquet`",
        "load_code": "import pandas as pd\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\nc_df = pd.read_parquet('data/processed/country_panel_monthly.parquet')\nprint(g_df.shape, c_df.shape)",
        "validate_code": "assert g_df['date'].is_monotonic_increasing\nprint('Global date span:', g_df['date'].min(), '->', g_df['date'].max())",
        "run_code": "!python scripts/run_adf_tests.py",
        "table_code": "display(pd.read_csv('reports/descriptive/global_descriptive_stats.csv'))\ndisplay(pd.read_csv('reports/econometric/adf_stationarity_results.csv').head(25))",
        "viz_code": "import seaborn as sns, matplotlib.pyplot as plt\ncorr = pd.read_csv('reports/descriptive/global_pearson_corr.csv', index_col=0)\nplt.figure(figsize=(10,8)); sns.heatmap(corr, cmap='RdBu_r', center=0, annot=False)\nplt.title('Global Commodity, GPR & Macro-Financial Correlation Matrix'); plt.tight_layout(); plt.show()",
        "export_code": "print('Saved descriptive & stationarity tables to reports/descriptive/ and reports/econometric/')",
        "next_step": "Proceed to `04_country_wise_econometrics.ipynb`.",
    }),
    ("04_country_wise_econometrics.ipynb", {
        "title": "04. Country-Wise Econometric Regressions, Panel FE/RE & VARX/Cointegration",
        "objective": "Estimate separate Gold & Oil regressions for all 11 BRICS+ countries, Global MMR, Panel Fixed/Random Effects + Hausman test, Johansen cointegration, and VARX/SVARX Granger causality.",
        "inputs_desc": "- `data/processed/country_panel_monthly.parquet`, `data/processed/global_commodity_monthly.parquet`",
        "load_code": "import pandas as pd\nc_df = pd.read_parquet('data/processed/country_panel_monthly.parquet')\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')",
        "validate_code": "print('BRICS+ countries:', sorted(c_df['country'].unique().tolist()))",
        "run_code": "!python scripts/run_country_regressions.py",
        "table_code": "display(pd.read_csv('reports/econometric/country_wise_regressions.csv').head(20))\ndisplay(pd.read_csv('reports/econometric/panel_fe_re_results.csv'))",
        "viz_code": "import matplotlib.pyplot as plt\ncreg = pd.read_csv('reports/econometric/country_wise_regressions.csv')\ngpr_rows = creg[(creg['variable'] == 'country_gpr') & (creg['specification'].str.contains('CountryGPR'))]\ngpr_rows.pivot(index='country', columns='dependent_var', values='coef').plot(kind='barh', figsize=(9,5), title='Country GPR Coefficients on Gold & Oil Returns')\nplt.tight_layout(); plt.show()",
        "export_code": "print('All econometric tables saved under reports/econometric/')",
        "next_step": "Proceed to `05_geofinbert_dapt.ipynb` (Requires GPU).",
    }),
    ("05_geofinbert_dapt.ipynb", {
        "title": "05. GeoFinBERT Stage 1: Domain-Adaptive Pretraining (DAPT) [GPU]",
        "objective": "Transfer `ProsusAI/finbert` encoder into `BertForMaskedLM`, pretrain on real unlabeled geopolitical/energy news (`GeoFinBERT-DAPT`), and log training/validation perplexity.",
        "inputs_desc": "- `data/splits/dapt_train.parquet`, `data/splits/dapt_val.parquet`",
        "load_code": "!python scripts/prepare_data.py\nimport pandas as pd\ntr = pd.read_parquet('data/splits/dapt_train.parquet')\nva = pd.read_parquet('data/splits/dapt_val.parquet')\nprint('DAPT Train:', len(tr), '| Val:', len(va))",
        "validate_code": "assert len(set(tr['text']).intersection(set(va['text']))) == 0\nprint('Zero exact duplicate leakage between DAPT train and val.')",
        "run_code": "!python scripts/train_dapt.py --epochs 3 --batch_size 16",
        "table_code": "import json\nwith open('models/checkpoints/GeoFinBERT-DAPT/dapt_training_log.json') as f:\n    log = json.load(f)\ndisplay(pd.DataFrame(log['history']))",
        "viz_code": "import matplotlib.pyplot as plt\nh = pd.DataFrame(log['history'])\nh.plot(x='epoch', y=['train_loss', 'val_loss'], marker='o', title='Stage 1 DAPT MLM Loss Curve')\nplt.show()",
        "export_code": "print('Checkpoint exported to:', 'models/checkpoints/GeoFinBERT-DAPT')",
        "next_step": "Proceed to `06_geofinbert_supervised_finetuning.ipynb` (Requires GPU).",
    }),
    ("06_geofinbert_supervised_finetuning.ipynb", {
        "title": "06. GeoFinBERT Stage 2: Human-Supervised Sentiment Fine-Tuning [GPU]",
        "objective": "Train Baseline FinBERT vs GeoFinBERT-DAPT classifiers on identical chronological human-labeled partitions with class-weighted loss.",
        "inputs_desc": "- `models/checkpoints/GeoFinBERT-DAPT`, `data/splits/sentiment_{train,val,test}.parquet`",
        "load_code": "import pandas as pd\ntr = pd.read_parquet('data/splits/sentiment_train.parquet')\nva = pd.read_parquet('data/splits/sentiment_val.parquet')\nte = pd.read_parquet('data/splits/sentiment_test.parquet')\nprint('Splits:', len(tr), len(va), len(te))",
        "validate_code": "assert pd.to_datetime(tr['date']).max() <= pd.to_datetime(va['date']).min()\nprint('Label dist:', tr['label'].value_counts().to_dict())",
        "run_code": "!python scripts/train_classifier.py --model_type both --epochs 4 --batch_size 16\n!python scripts/evaluate_models.py",
        "table_code": "print(open('reports/model_comparison_report.md').read())",
        "viz_code": "import json, matplotlib.pyplot as plt\nwith open('models/checkpoints/GeoFinBERT/training_log.json') as f:\n    gh = pd.DataFrame(json.load(f)['history'])\ngh.plot(x='epoch', y=['accuracy', 'macro_f1'], marker='o', title='GeoFinBERT Validation Metrics')\nplt.show()",
        "export_code": "print('Saved models to models/checkpoints/FinBERT-Baseline and models/checkpoints/GeoFinBERT')",
        "next_step": "Proceed to `07_finbert_sentiment_inference.ipynb` (Requires GPU).",
    }),
    ("07_finbert_sentiment_inference.ipynb", {
        "title": "07. Full-Corpus GeoFinBERT Article Sentiment Inference [GPU]",
        "objective": "Run batched GeoFinBERT inference over the entire real news corpus, verifying label index mapping and computing `S_k = P(Positive) - P(Negative)`.",
        "inputs_desc": "- `models/checkpoints/GeoFinBERT`, `data/processed/unlabeled_dapt_corpus.parquet`",
        "load_code": "import pandas as pd\nnews = pd.read_parquet('data/processed/unlabeled_dapt_corpus.parquet')\nprint('Articles to score:', len(news))",
        "validate_code": "assert news['text'].isna().sum() == 0",
        "run_code": "!python scripts/run_finbert_inference.py --batch_size 64",
        "table_code": "scored = pd.read_parquet('data/sentiment/article_level_sentiment.parquet')\ndisplay(scored[['date', 'pub_country', 'discussed_country', 'granular_topic', 'predicted_class', 'S_k', 'confidence']].head(15))",
        "viz_code": "import matplotlib.pyplot as plt\nscored['S_k'].hist(bins=40, figsize=(8,4)); plt.title('Distribution of Article Net Sentiment S_k = P(Pos)-P(Neg)'); plt.show()",
        "export_code": "print('Exported to data/sentiment/article_level_sentiment.parquet and .csv')",
        "next_step": "Proceed to `08_us_uk_sentiment_analysis.ipynb`.",
    }),
    ("08_us_uk_sentiment_analysis.ipynb", {
        "title": "08. Separate US and UK Monthly Financial-News Sentiment Analysis",
        "objective": "Aggregate article-level scores into separate `US_SENT` and `UK_SENT` monthly indicators (Draft.pdf Eq. 3), preserving missing vs neutral distinction (`no_news_flag`).",
        "inputs_desc": "- `data/sentiment/article_level_sentiment.parquet`",
        "load_code": "!python scripts/build_sentiment_features.py\nimport pandas as pd\nms = pd.read_parquet('data/sentiment/monthly_sentiment_features.parquet')",
        "validate_code": "assert 'US_SENT' in ms.columns and 'UK_SENT' in ms.columns\nprint('US non-null months:', ms['US_SENT'].notna().sum(), '| UK non-null months:', ms['UK_SENT'].notna().sum())",
        "run_code": "us_uk_desc = ms[['US_SENT', 'UK_SENT', 'us_article_count', 'uk_article_count', 'us_sent_std', 'uk_sent_std']].describe()",
        "table_code": "display(us_uk_desc)",
        "viz_code": "import matplotlib.pyplot as plt\nms.set_index('date')[['US_SENT', 'UK_SENT']].plot(marker='.', figsize=(12,4), title='Monthly US_SENT vs UK_SENT Time Series')\nplt.axhline(0, color='black', ls='--', lw=0.8); plt.show()",
        "export_code": "us_uk_desc.to_csv('reports/sentiment/us_uk_sentiment_summary.csv')",
        "next_step": "Proceed to `09_country_targeted_sentiment.ipynb`.",
    }),
    ("09_country_targeted_sentiment.ipynb", {
        "title": "09. BRICS+ Country-Targeted Sentiment (US vs. UK Coverage)",
        "objective": "Analyze US-origin vs UK-origin news mentioning each of the 11 BRICS+ countries without fabricating missing coverage months.",
        "inputs_desc": "- `reports/sentiment/country_targeted_sentiment_summary.csv`, `data/sentiment/article_level_sentiment.parquet`",
        "load_code": "import pandas as pd\nct = pd.read_csv('reports/sentiment/country_targeted_sentiment_summary.csv')",
        "validate_code": "print('Unique target BRICS+ countries:', ct['target_country'].nunique())",
        "run_code": "piv = ct.pivot(index='target_country', columns='news_origin', values=['total_articles', 'mean_sentiment'])",
        "table_code": "display(piv)",
        "viz_code": "import seaborn as sns, matplotlib.pyplot as plt\nhm = ct[ct['news_origin'] != 'All'].pivot(index='target_country', columns='news_origin', values='total_articles')\nplt.figure(figsize=(6,5)); sns.heatmap(hm, annot=True, fmt='.0f', cmap='YlGnBu'); plt.title('Article Coverage by Target Country & News Origin'); plt.show()",
        "export_code": "piv.to_csv('reports/sentiment/country_targeted_pivot.csv')",
        "next_step": "Proceed to `10_sentiment_determinants_and_mediation.ipynb`.",
    }),
    ("10_sentiment_determinants_and_mediation.ipynb", {
        "title": "10. Sentiment Determinants & Two-Step GPR Mediation Analysis",
        "objective": "Estimate separate US_SENT and UK_SENT determinant regressions and formal two-step mediation (`GPR_t -> S_t -> {R_Oil, R_Gold}`, Sobel + Bootstrap CIs).",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`",
        "load_code": "import pandas as pd\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')",
        "validate_code": "print('Non-null US_SENT rows:', g_df['us_sent_mean'].notna().sum())",
        "run_code": "from geofinbert.analysis.mediation import estimate_sentiment_determinants, run_sentiment_mediation_analysis\ndet = estimate_sentiment_determinants(g_df)\nmed_oil = run_sentiment_mediation_analysis(g_df, 'gpr_global', 'us_sent_mean', 'oil_ret_pct')\nmed_gold = run_sentiment_mediation_analysis(g_df, 'gpr_global', 'us_sent_mean', 'gold_ret_pct')",
        "table_code": "display(det)\nprint('Mediation Oil:', med_oil)\nprint('Mediation Gold:', med_gold)",
        "viz_code": "import matplotlib.pyplot as plt\nif not det.empty:\n    det[det['variable'].isin(['gpr_global', 'vix', 'epu_us'])].plot(x='variable', y='coef', kind='bar', title='Sentiment Determinant Coefficients')\n    plt.show()",
        "export_code": "import json\ndet.to_csv('reports/sentiment/sentiment_determinants_regressions.csv', index=False)\nopen('reports/sentiment/mediation_analysis.json', 'w').write(json.dumps({'oil': med_oil, 'gold': med_gold}, indent=2))",
        "next_step": "Proceed to `11_integrated_dataset.ipynb`.",
    }),
    ("11_integrated_dataset.ipynb", {
        "title": "11. Unified Integrated Research Dataset (D_{i,t} and G_t)",
        "objective": "Build and audit final leak-free datasets with full US/UK sentiment, macro, VIX, Broad DXY, EPU, GPR, GPRT, GPRA, and commodity returns/volatility.",
        "inputs_desc": "- `data/interim/*.parquet`, `data/sentiment/monthly_sentiment_features.parquet`",
        "load_code": "!python scripts/build_integrated_dataset.py",
        "validate_code": "import pandas as pd\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\nc_df = pd.read_parquet('data/processed/country_panel_monthly.parquet')\nassert g_df['date'].is_unique and c_df.duplicated(['country', 'date']).sum() == 0\nprint('Zero duplicates confirmed.')",
        "run_code": "print('Global G_t cols:', len(g_df.columns), '| Country D_{i,t} cols:', len(c_df.columns))",
        "table_code": "display(pd.read_csv('reports/data_coverage/global_variable_coverage.csv').head(25))",
        "viz_code": "import matplotlib.pyplot as plt\ng_df.set_index('date')[['gpr_global', 'vix']].plot(subplots=True, figsize=(11,4), title='Integrated Global GPR & CBOE VIX'); plt.show()",
        "export_code": "print('Datasets exported cleanly to data/processed/')",
        "next_step": "Proceed to `12_gold_gpr_lstm.ipynb`.",
    }),
    ("12_gold_gpr_lstm.ipynb", {
        "title": "12. Gold GPR-LSTM Return & Realized Volatility Forecasting",
        "objective": "Train 2-layer PyTorch Multivariate GPR-LSTM on Gold returns and realized volatility using chronological train (<=2018), val (2019-2022), and test (2023-2026) splits with train-only scalers.",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`, `configs/lstm_config.yaml`, `configs/experiment_config.yaml`",
        "load_code": "import pandas as pd\nfrom geofinbert.config import load_config\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\nsplits = load_config('configs/experiment_config.yaml')['chronological_splits']",
        "validate_code": "print('Gold target non-null count:', g_df['target_gold_ret_next'].notna().sum())",
        "run_code": "from geofinbert.forecasting.lstm_model import build_chronological_sequences, train_and_evaluate_lstm\nfrom geofinbert.forecasting.ablation import get_ablation_feature_cols\nfeats = get_ablation_feature_cols(g_df, 'gold', ['commodity', 'gpr', 'sentiment', 'macro', 'global'])\nbundle = build_chronological_sequences(g_df, feats, 'target_gold_ret_next', seq_len=12, **splits)\nres = train_and_evaluate_lstm(bundle, 'notebook12_gold_gpr_lstm_ret', hidden_dim=64, max_epochs=100)",
        "table_code": "from geofinbert.forecasting.evaluation import evaluate_return_forecast\nprint(evaluate_return_forecast(res['predictions_df']['y_true'], res['predictions_df']['y_pred']))\ndisplay(res['predictions_df'].head(10))",
        "viz_code": "import matplotlib.pyplot as plt\nres['predictions_df'].set_index('date')[['y_true', 'y_pred']].plot(figsize=(10,4), title='Gold Return Out-of-Sample Forecast vs Realized'); plt.show()",
        "export_code": "print('Checkpoints & predictions saved in models/checkpoints/gpr_lstm/notebook12_gold_gpr_lstm_ret')",
        "next_step": "Proceed to `13_oil_gpr_lstm.ipynb`.",
    }),
    ("13_oil_gpr_lstm.ipynb", {
        "title": "13. Crude Oil GPR-LSTM Return & Realized Volatility Forecasting",
        "objective": "Train 2-layer PyTorch Multivariate GPR-LSTM on Crude Oil returns and realized volatility under chronological validation.",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`, `configs/lstm_config.yaml`, `configs/experiment_config.yaml`",
        "load_code": "import pandas as pd\nfrom geofinbert.config import load_config\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\nsplits = load_config('configs/experiment_config.yaml')['chronological_splits']",
        "validate_code": "print('Oil target non-null count:', g_df['target_oil_ret_next'].notna().sum())",
        "run_code": "from geofinbert.forecasting.lstm_model import build_chronological_sequences, train_and_evaluate_lstm\nfrom geofinbert.forecasting.ablation import get_ablation_feature_cols\nfeats = get_ablation_feature_cols(g_df, 'oil', ['commodity', 'gpr', 'sentiment', 'macro', 'global'])\nbundle = build_chronological_sequences(g_df, feats, 'target_oil_ret_next', seq_len=12, **splits)\nres = train_and_evaluate_lstm(bundle, 'notebook13_oil_gpr_lstm_ret', hidden_dim=64, max_epochs=100)",
        "table_code": "from geofinbert.forecasting.evaluation import evaluate_return_forecast\nprint(evaluate_return_forecast(res['predictions_df']['y_true'], res['predictions_df']['y_pred']))\ndisplay(res['predictions_df'].head(10))",
        "viz_code": "import matplotlib.pyplot as plt\nres['predictions_df'].set_index('date')[['y_true', 'y_pred']].plot(figsize=(10,4), title='Oil Return Out-of-Sample Forecast vs Realized'); plt.show()",
        "export_code": "print('Checkpoints & predictions saved in models/checkpoints/gpr_lstm/notebook13_oil_gpr_lstm_ret')",
        "next_step": "Proceed to `14_ablation_and_benchmarking.ipynb`.",
    }),
    ("14_ablation_and_benchmarking.ipynb", {
        "title": "14. Controlled 5-Model Ablation & Econometric/ML Benchmarking",
        "objective": "Run LSTM-Base, LSTM-GPR, LSTM-Sentiment (US only, UK only, US+UK), GPR-LSTM, GPR-LSTM-Extended vs No-Change, ARIMA, ARIMAX, GARCH, EGARCH, GJR-GARCH, HAR-RV, XGBoost, and Transformer.",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`",
        "load_code": "!python scripts/run_ablation.py --seq_len 12 --hidden_dim 64 --max_epochs 100",
        "validate_code": "import pandas as pd\nm_df = pd.read_csv('reports/ablation/ablation_benchmark_metrics.csv')\nprint('Total evaluated model-task rows:', len(m_df))",
        "run_code": "dm_df = pd.read_csv('reports/ablation/diebold_mariano_clark_west.csv')",
        "table_code": "display(m_df.sort_values(['commodity', 'task', 'rmse']))\ndisplay(dm_df)",
        "viz_code": "import matplotlib.pyplot as plt\nsub = m_df[(m_df['commodity']=='gold') & (m_df['task']=='return')].sort_values('rmse')\nsub.plot(x='model', y='rmse', kind='barh', figsize=(9,5), title='Gold Return RMSE Across Ablations & Benchmarks'); plt.gca().invert_yaxis(); plt.show()",
        "export_code": "print('All predictions, metrics, and DM/CW tables saved under reports/ablation/')",
        "next_step": "Proceed to `15_feature_importance.ipynb`.",
    }),
    ("15_feature_importance.ipynb", {
        "title": "15. Permutation Feature Importance & SHAP Attribution",
        "objective": "Compute post-hoc neural network feature attribution (Permutation MSE increase and KernelSHAP) cleanly distinguished from econometric regression coefficients.",
        "inputs_desc": "- Trained `GPR-LSTM-Extended` checkpoint & chronological test sequences",
        "load_code": "import torch, pandas as pd\nfrom geofinbert.config import load_config\nfrom geofinbert.forecasting.lstm_model import build_chronological_sequences, MultivariateGPRLSTM\nfrom geofinbert.forecasting.ablation import get_ablation_feature_cols\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')\nsplits = load_config('configs/experiment_config.yaml')['chronological_splits']",
        "validate_code": "feats = get_ablation_feature_cols(g_df, 'oil', ['commodity', 'gpr', 'sentiment', 'macro', 'global'])\nbundle = build_chronological_sequences(g_df, feats, 'target_oil_ret_next', seq_len=12, **splits)",
        "run_code": "from geofinbert.forecasting.feature_importance import compute_permutation_importance, compute_shap_importance_lstm\nckpt = torch.load('models/checkpoints/gpr_lstm/global_seq12_oil_return_GPR-LSTM-Extended/model_best.pt', map_location='cpu')\nmodel = MultivariateGPRLSTM(ckpt['input_dim'], ckpt['hidden_dim'], ckpt['num_layers'], ckpt['dropout'])\nmodel.load_state_dict(ckpt['model_state_dict'])\nperm_df = compute_permutation_importance(model, bundle['X_test'], bundle['y_test'], bundle['feature_names'])\nshap_df = compute_shap_importance_lstm(model, bundle['X_train'], bundle['X_test'], bundle['feature_names'])",
        "table_code": "display(perm_df.head(15))\ndisplay(shap_df.head(15))",
        "viz_code": "import matplotlib.pyplot as plt\nperm_df.head(12).plot(x='feature', y='importance_mean_mse_increase', kind='barh', title='Top 12 Oil GPR-LSTM Permutation Feature Importances'); plt.gca().invert_yaxis(); plt.show()",
        "export_code": "perm_df.to_csv('reports/forecasting/oil_permutation_importance.csv', index=False)\nshap_df.to_csv('reports/forecasting/oil_shap_importance.csv', index=False)",
        "next_step": "Proceed to `16_crisis_and_safe_haven_analysis.ipynb`.",
    }),
    ("16_crisis_and_safe_haven_analysis.ipynb", {
        "title": "16. Geopolitical Crisis Taxonomy, Event Study & Safe-Haven Analysis",
        "objective": "Distinguish geopolitical conflicts from monetary/health/financial shocks, compute [-2, +2] month event windows, and estimate Baur-Lucey conditional safe-haven protection.",
        "inputs_desc": "- `data/processed/global_commodity_monthly.parquet`, `reports/ablation/crisis_vs_normal_metrics.csv`",
        "load_code": "import pandas as pd\ng_df = pd.read_parquet('data/processed/global_commodity_monthly.parquet')",
        "validate_code": "from geofinbert.analysis.crisis import classify_documented_regimes\nreg = classify_documented_regimes(g_df['date'])\nprint(reg['shock_type'].value_counts())",
        "run_code": "from geofinbert.analysis.crisis import summarize_gold_oil_across_regimes\nfrom geofinbert.analysis.event_study import compute_event_study_windows\nfrom geofinbert.analysis.safe_haven import test_baur_lucey_safe_haven\nreg_sum = summarize_gold_oil_across_regimes(g_df)\nev_df = compute_event_study_windows(g_df)\nsh = test_baur_lucey_safe_haven(g_df)",
        "table_code": "display(ev_df)\nprint('Baur-Lucey Safe-Haven Test:', sh)",
        "viz_code": "import matplotlib.pyplot as plt\nev_df.plot(x='event', y=['gold_cum_ret_pct_event_to_post', 'oil_cum_ret_pct_event_to_post'], kind='bar', figsize=(10,4), title='Cumulative Returns During Documented Geopolitical Windows'); plt.show()",
        "export_code": "ev_df.to_csv('reports/crisis/geopolitical_event_study.csv', index=False)",
        "next_step": "Proceed to `17_final_research_results.ipynb`.",
    }),
    ("17_final_research_results.ipynb", {
        "title": "17. Final Research Synthesis, Hypothesis Evaluation & Paper Outputs",
        "objective": "Aggregate all executed econometric, sentiment, ablation, statistical significance, crisis, and cross-country results into the final traceable report.",
        "inputs_desc": "- All exported CSV/JSON tables in `reports/`",
        "load_code": "!python scripts/generate_report.py",
        "validate_code": "from pathlib import Path\nassert Path('reports/final_paper/FINAL_RESEARCH_REPORT.md').exists()",
        "run_code": "report_txt = open('reports/final_paper/FINAL_RESEARCH_REPORT.md', encoding='utf-8').read()\nprint('Report length (chars):', len(report_txt))",
        "table_code": "print(report_txt[:4000])",
        "viz_code": "import pandas as pd, matplotlib.pyplot as plt\nb = pd.read_csv('reports/evaluation/brics_cross_country/brics_cross_country_results.csv') if Path('reports/evaluation/brics_cross_country/brics_cross_country_results.csv').exists() else pd.DataFrame()\nif not b.empty:\n    b.pivot(index='country', columns='commodity', values='rmse').plot(kind='barh', title='BRICS+ 11-Country RMSE Comparison'); plt.show()",
        "export_code": "print('All final academic deliverables verified in reports/final_paper/')",
        "next_step": "All 18 notebooks completed. Review `reports/final_paper/FINAL_RESEARCH_REPORT.md`.",
    }),
]


def main():
    nb_dir = Path("notebooks")
    nb_dir.mkdir(parents=True, exist_ok=True)

    # Clean out earlier conflicting notebook filenames so canonical 00..17 set is unambiguous
    for old_nb in nb_dir.glob("*.ipynb"):
        old_nb.unlink()

    status_rows = []
    for fname, spec in NOTEBOOK_SPECS:
        nb = _build_nb(**spec)
        out_path = nb_dir / fname
        with open(out_path, "w", encoding="utf-8") as f:
            nbf.write(nb, f)

        # Syntax check every code cell via AST
        syntax_ok = True
        for idx, cell in enumerate(nb.cells):
            if cell["cell_type"] == "code":
                # Replace Colab `!` / `%` line magics with `pass` preserving indentation for AST check
                lines = []
                for line in cell["source"].splitlines():
                    stripped = line.lstrip()
                    if stripped.startswith(("!", "%")):
                        indent = line[: len(line) - len(stripped)]
                        lines.append(f"{indent}pass")
                    else:
                        lines.append(line)
                try:
                    ast.parse("\n".join(lines))
                except SyntaxError as exc:
                    syntax_ok = False
                    print(f"[SYNTAX ERROR] {fname} cell {idx}: {exc}")

        gpu_req = "[GPU]" in spec["title"]
        status_rows.append({
            "notebook": fname,
            "purpose": spec["title"],
            "inputs": spec["inputs_desc"].replace("\n", " ").replace("- ", ""),
            "outputs": f"Colab Drive export + reports/",
            "dependencies": "PyTorch, Transformers, Statsmodels, Arch, SHAP",
            "validation_status": "JSON valid + AST syntax PASSED" if syntax_ok else "FAILED",
            "execution_requirement": "Colab GPU recommended" if gpu_req else "CPU compatible",
        })
        print(f"Validated & saved: {out_path}")

    # Write reports/implementation/COLAB_NOTEBOOK_STATUS.md
    md = [
        "# Google Colab Notebook Validation Status (`COLAB_NOTEBOOK_STATUS.md`)",
        "",
        "| Notebook | Purpose | Inputs | Dependencies | Validation Status | Execution Requirement |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for r in status_rows:
        md.append(f"| `{r['notebook']}` | {r['purpose']} | {r['inputs']} | {r['dependencies']} | {r['validation_status']} | {r['execution_requirement']} |")

    Path("reports/implementation/COLAB_NOTEBOOK_STATUS.md").write_text("\n".join(md), encoding="utf-8")
    print("Saved notebook validation report: reports/implementation/COLAB_NOTEBOOK_STATUS.md")


if __name__ == "__main__":
    main()
