// ES modules load relative to the selected study's mounted dashboard.
export const localFetch = (path, options) =>
  fetch(new URL(path.replace(/^\//, ""), import.meta.url), options);
