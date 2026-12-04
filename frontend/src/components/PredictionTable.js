import React from "react";

function formatPrice(value) {
    return Number(value).toLocaleString(undefined, {
        minimumFractionDigits: 2,
        maximumFractionDigits: 2,
    });
}

function PredictionTable({ prediction }) {
    if (!prediction) {
        return null;
    }

    return (
        <table className="result-table">
            <caption>Next-day close from the saved model</caption>
            <tbody>
                <tr>
                    <th scope="row">Last close ({prediction.last_date})</th>
                    <td>{formatPrice(prediction.last_close)}</td>
                </tr>
                <tr>
                    <th scope="row">Predicted next close</th>
                    <td>{formatPrice(prediction.predicted_close)}</td>
                </tr>
                <tr>
                    <th scope="row">Model</th>
                    <td>{prediction.model_type}</td>
                </tr>
                <tr>
                    <th scope="row">Training range end</th>
                    <td>{prediction.training_end || "not recorded"}</td>
                </tr>
            </tbody>
        </table>
    );
}

export default PredictionTable;
