import React, { useEffect, useState } from "react";
import { getModels, getPrediction } from "../services/api";
import PredictionTable from "../components/PredictionTable";
import StockChart from "../components/StockChart";
import NewsSentiment from "../components/NewsSentiment";
import "./Home.css";

const COMPANIES = [
    { symbol: "AAPL", label: "Apple (AAPL)" },
    { symbol: "MSFT", label: "Microsoft (MSFT)" },
    { symbol: "GOOGL", label: "Alphabet (GOOGL)" },
];

function Home() {
    const [company, setCompany] = useState("AAPL");
    const [trained, setTrained] = useState(null);
    const [prediction, setPrediction] = useState(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState(null);

    useEffect(() => {
        getModels()
            .then((result) => setTrained(result.tickers || []))
            .catch(() => setTrained(null));
    }, []);

    const handlePredict = async () => {
        setLoading(true);
        setError(null);
        setPrediction(null);
        try {
            const result = await getPrediction(company);
            setPrediction(result);
        } catch (err) {
            const detail = err.response?.data?.detail;
            setError(
                typeof detail === "string"
                    ? detail
                    : "The forecast request failed. Is the API running?"
            );
        } finally {
            setLoading(false);
        }
    };

    const missingModel = Array.isArray(trained) && !trained.includes(company);

    return (
        <main className="page">
            <p className="banner">
                Research demo, not financial advice. The figure is a model estimate of the next
                close from lagged closes, not a recommendation to buy or sell.
            </p>
            <header>
                <h1>Stock close forecast</h1>
                <p>
                    Choose a ticker that already has a saved model. The API downloads the recent
                    adjusted closes, scales them with the training scaler, and forecasts the next close.
                </p>
            </header>

            <div className="controls">
                <label htmlFor="company">Company</label>
                <select
                    id="company"
                    value={company}
                    onChange={(event) => {
                        setCompany(event.target.value);
                        setPrediction(null);
                        setError(null);
                    }}
                >
                    {COMPANIES.map((item) => (
                        <option key={item.symbol} value={item.symbol}>
                            {item.label}
                        </option>
                    ))}
                </select>
                <button type="button" onClick={handlePredict} disabled={loading}>
                    {loading ? "Forecasting..." : "Forecast next close"}
                </button>
            </div>

            {missingModel && !error && (
                <p className="warning">
                    No saved model for {company}. Train one from the repository root before calling
                    the API. The README has the command.
                </p>
            )}
            {error && <p className="warning">{error}</p>}

            {prediction && (
                <div className="results">
                    <PredictionTable prediction={prediction} />
                    <StockChart
                        history={prediction.history}
                        predictedClose={prediction.predicted_close}
                    />
                    <p className="note">{prediction.disclaimer}</p>
                    <NewsSentiment company={company} />
                </div>
            )}
        </main>
    );
}

export default Home;
