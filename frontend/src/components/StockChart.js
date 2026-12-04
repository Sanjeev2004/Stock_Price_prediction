import React from "react";
import { Line } from "react-chartjs-2";
import {
    Chart as ChartJS,
    CategoryScale,
    LinearScale,
    PointElement,
    LineElement,
    Title,
    Tooltip,
    Legend,
} from "chart.js";

ChartJS.register(CategoryScale, LinearScale, PointElement, LineElement, Title, Tooltip, Legend);

function StockChart({ history, predictedClose }) {
    if (!history || history.length === 0 || predictedClose == null) {
        return null;
    }

    const labels = history.map((point) => point.date);
    labels.push("Next");
    const historical = history.map((point) => point.close);
    const predicted = Array(history.length - 1).fill(null);
    predicted.push(history[history.length - 1].close, predictedClose);

    const data = {
        labels,
        datasets: [
            {
                label: "Adjusted close used as input",
                data: historical,
                borderColor: "#0f6e56",
                backgroundColor: "#0f6e56",
                spanGaps: false,
            },
            {
                label: "Predicted next close",
                data: predicted,
                borderColor: "#b45309",
                backgroundColor: "#b45309",
                spanGaps: true,
            },
        ],
    };

    const options = {
        responsive: true,
        plugins: {
            legend: { position: "top" },
            title: {
                display: true,
                text: "Look-back window and one next-day forecast",
            },
        },
        scales: {
            x: {
                title: { display: true, text: "Session" },
                ticks: {
                    autoSkip: false,
                    maxRotation: 45,
                    minRotation: 0,
                    callback(value) {
                        const labels = this.chart.data.labels;
                        const last = labels.length - 1;
                        const step = Math.max(1, Math.ceil(last / 6));
                        if (value === 0 || value === last || value % step === 0) {
                            return labels[value];
                        }
                        return null;
                    },
                },
            },
            y: { title: { display: true, text: "Close" } },
        },
    };

    return (
        <div className="chart-container">
            <Line options={options} data={data} />
        </div>
    );
}

export default StockChart;
