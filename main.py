from fastapi import FastAPI, UploadFile, File, HTTPException
import pandas as pd
import numpy as np
import io

from credits_scoring.credit_scoring_model import CreditScoringModel
from config.FinAI_config import config
from langchain_core.messages import HumanMessage
from financial_ai.FinAi import TradingAgent

app = FastAPI()

@app.post("/credit_score/predict")
async def credit_score_predict(file: UploadFile = File(...)):
    if not file.filename.endswith('.csv'):
        print(f"DEBUG: Received file name: {file.filename}")
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")
    try:
        contents = await file.read()
        data = io.BytesIO(contents)
        df = pd.read_csv(data)
        input_data = df.select_dtypes(include=[np.number]).values.astype(np.float32)
        model = CreditScoringModel()
        prediction = model.predict(input_data)
        print("Here is OK")
        return prediction
    except Exception as e:
        raise HTTPException(status_code=400, detail="Invalid file type. Please upload a CSV.")

@app.post("/financial_ai")
async def financial_ai_request(message: str):
    agent = TradingAgent()
    thread_config = {"configurable": {"thread_id": "user_123"}}

    initial_input = {
        "messages": [HumanMessage(content=message)],
        "portfolio": {"CASH": 5000.0},
        "trade_history": [],
        "investment_plan": "Growth focused, medium risk."
    }

    try:
        chat_history = agent.run_trading_agent(initial_input, thread_config)

        if not chat_history:
            raise HTTPException(status_code=500, detail="Agent failed to produce a response history.")

        latest_response = chat_history[-1].content

        return {
            "status": "success",
            "response": latest_response
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent Error: {str(e)}")