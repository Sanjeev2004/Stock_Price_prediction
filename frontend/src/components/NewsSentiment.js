import React, { useEffect, useState } from "react";
import { getSentiment } from "../services/api";

function NewsSentiment({ company }) {
    const [payload, setPayload] = useState(null);
    const [error, setError] = useState(null);

    useEffect(() => {
        let cancelled = false;
        setPayload(null);
        setError(null);
        getSentiment(company)
            .then((result) => {
                if (!cancelled) {
                    setPayload(result);
                }
            })
            .catch(() => {
                if (!cancelled) {
                    setError("The sentiment request failed.");
                }
            });
        return () => {
            cancelled = true;
        };
    }, [company]);

    return (
        <section className="panel">
            <h2>News sentiment</h2>
            {error && <p>{error}</p>}
            {payload && (
                <p>
                    {payload.available
                        ? `Score for ${payload.company}: ${payload.sentiment_score}`
                        : payload.detail}
                </p>
            )}
        </section>
    );
}

export default NewsSentiment;
