import axios from "axios";

const API_URL = process.env.REACT_APP_API_URL || "http://127.0.0.1:8000";

export const getModels = async () => {
    const response = await axios.get(`${API_URL}/models`);
    return response.data;
};

export const getPrediction = async (company) => {
    const response = await axios.post(`${API_URL}/predict`, { company });
    return response.data;
};

export const getSentiment = async (company) => {
    const response = await axios.get(`${API_URL}/sentiment/${company}`);
    return response.data;
};
