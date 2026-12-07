export const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '').replace(/\/+$/, '');
export function apiNetworkError(error: unknown, action: string): string {
  if (error instanceof TypeError) return `${action}：无法连接后端服务，请确认服务已启动。`;
  return error instanceof Error ? error.message : action;
}
