// Configure the generated hey-api client for SAME-ORIGIN requests.
// Dev: Vite proxies /api -> 127.0.0.1:8090. Prod: FastAPI serves this app on
// the same origin. Empty baseUrl => relative URLs work in both, and after the
// private->public switch nothing needs to change here.
import { client } from "../client/client.gen";

client.setConfig({ baseUrl: "" });

export { client };
