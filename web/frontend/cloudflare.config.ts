export default {
  worker: {
    name: "bacterial-colony-counter",
    compatibilityDate: "2026-12-09",
    observability: {
      enabled: true,
      headSamplingRate: 1,
      logs: {
        enabled: true,
        headSamplingRate: 1,
        persist: true,
      },
      traces: {
        enabled: true,
        headSamplingRate: 0.1,
        persist: true,
      },
    },
    assets: {
      notFoundHandling: "single-page-application",
    },
  },
};
