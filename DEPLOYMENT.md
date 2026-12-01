# Free Internet Deployment Guide — Market Pilot AI Quant Terminal

Deploy **Market Pilot** live on the public internet at **\$0 cost (no credit card required)** using any of the three cloud options below.

---

## Option 1: Streamlit Community Cloud (Fastest — Free Forever, Live URL in ~2 Mins)

Best for instant sharing of your Neo-Brutalist dashboard via a public `https://your-app.streamlit.app` URL.

### Step 1: Push Your Code to GitHub
1. Create a new public (or private) repository on [github.com](https://github.com/new) named `Market_pilot`.
2. Push your local repository from `d:\Market_pilot`:
   ```bash
   git remote add origin https://github.com/<YOUR_USERNAME>/Market_pilot.git
   git branch -M main
   git push -u origin main
   ```

### Step 2: Deploy on Streamlit Cloud
1. Go to **[share.streamlit.io](https://share.streamlit.io/)** and sign in with your **GitHub** account.
2. Click **Create app** $\rightarrow$ **Deploy a public app from GitHub**.
3. Fill in:
   - **Repository**: `<YOUR_USERNAME>/Market_pilot`
   - **Branch**: `main`
   - **Main file path**: `dashboard/app.py`
4. Click **Advanced settings** $\rightarrow$ select **Python 3.10**.
5. Click **Deploy!**.

> **Note:** On first boot in a clean cloud container, `dashboard/app.py` automatically downloads live market data via `yfinance` and bootstraps the Multi-Model Zoo (`PPO`, `A2C`, `DQN`, `HistGBM`, `RandomForest`, `Ensemble`) in ~15 seconds, then caches them in memory.

---

## Option 2: Hugging Face Spaces (Free 16 GB RAM & 2 vCPU — Best for Multi-Model RL)

If you want more RAM for training large **SAC / PPO / DQN** agents directly in the cloud, Hugging Face Spaces gives **16 GB RAM free forever** using the included [`Dockerfile`](Dockerfile).

### Step 1: Create a Free Space
1. Sign up / log in at **[huggingface.co/spaces](https://huggingface.co/spaces)**.
2. Click **+ New Space**.
3. Set:
   - **Space name**: `market-pilot-quant`
   - **SDK**: Select **Docker** $\rightarrow$ **Blank**.
   - **Hardware**: **CPU basic · 2 vCPU · 16 GB · FREE**.
4. Click **Create Space**.

### Step 2: Push Repository to Hugging Face
```bash
git remote add hf https://huggingface.co/spaces/<YOUR_HF_USERNAME>/market-pilot-quant
git push hf master:main
```
*(Or upload the files directly in the Hugging Face **Files** tab — the included [`Dockerfile`](Dockerfile) automatically exposes port `7860` and boots `dashboard/app.py`.)*

Your app will be live at:
`https://huggingface.co/spaces/<YOUR_HF_USERNAME>/market-pilot-quant`

---

## Option 3: Snowflake Free Trial (30-Day Free \$400 Credits — No Credit Card)

Run the native **Streamlit in Snowflake (SiS)** terminal inside Snowflake Data Cloud:

1. Sign up at **[signup.snowflake.com](https://signup.snowflake.com/)** (select **Standard** or **Enterprise** edition on AWS/Azure; no credit card required).
2. Open **Snowsight** $\rightarrow$ **Projects** $\rightarrow$ **Worksheets** $\rightarrow$ run [`snowflake/setup_snowflake.sql`](snowflake/setup_snowflake.sql) to create `QUANT_WH` (auto-suspends after 60s), `MARKET_PILOT_DB`, and tables.
3. Go to **Projects** $\rightarrow$ **Streamlit** $\rightarrow$ **+ Streamlit App**:
   - **Warehouse**: `QUANT_WH`
   - **Database / Schema**: `MARKET_PILOT_DB.QUANT_STRATEGY`
   - Paste [`snowflake/streamlit_in_snowflake.py`](snowflake/streamlit_in_snowflake.py) and verify packages from [`snowflake/environment.yml`](snowflake/environment.yml).
4. Click **Run** to launch securely inside your Snowflake workspace.
