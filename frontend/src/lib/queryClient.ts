import { QueryClient } from "@tanstack/react-query";

// Polling-based realtime (see DASHBOARD_REVAMP_PLAN.md: SSE is buffered through
// Cloudflare tunnels). Per-query refetchInterval is set at the call site to
// mirror the legacy cadence (status/prices 15s, payout/context 60s, etc.).
export const queryClient = new QueryClient({
  defaultOptions: {
    queries: {
      staleTime: 10_000,
      retry: 1,
      refetchOnWindowFocus: false,
    },
  },
});
