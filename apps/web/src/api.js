import axios from "axios";

/** Cloud API origin when set (e.g. ECS Express URL). Empty = same-origin / Vite proxy. */
export const API_BASE = (import.meta.env.VITE_API_URL || "").replace(/\/$/, "");

export const http = axios.create({
  baseURL: API_BASE,
});

/** Absolute API path for <a href> and pdf.js (axios baseURL does not apply). */
export function apiUrl(path) {
  const suffix = path.startsWith("/") ? path : `/${path}`;
  return `${API_BASE}${suffix}`;
}

export function errorText(error) {
  const detail = error?.response?.data?.detail;
  if (!detail) return "The request failed.";
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail.rejected)) {
    return detail.rejected.map((item) => `${item.filename}: ${item.reason}`).join(" ");
  }
  return "The request failed.";
}

export const FIELD_LABELS = {
  vendor_address: "Vendor address",
  customer_billing_address: "Customer billing address",
};

export const LAYER_LABELS = {
  correct: "Character fix",
  boundary: "Boundary cleanup",
  fallback: "Reader agreement",
};
