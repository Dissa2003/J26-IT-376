// Constant-arrival-rate load (open model, avoiding coordinated omission) through the inline path.
//
//   k6 run -e TARGET_URL=https://localhost:8443 -e TOKEN=<signed JWT> -e RPS=100 benchmarks/k6_gateway.js
//
// Or without installing k6, with the system running (host.docker.internal reaches this machine):
//   docker run --rm -i -e TARGET_URL=https://host.docker.internal:8443 -e TOKEN=... -e RPS=100 \
//     grafana/k6:0.54.0 run - < benchmarks/k6_gateway.js
//
// Create a token with: python -m transverify.token vip-load enterprise_customer VIP_PREMIUM
import http from 'k6/http';
import { check } from 'k6';

const RPS = Number(__ENV.RPS || 100);
const DURATION = __ENV.DURATION || '200s';
const WARMUP = __ENV.WARMUP || '60s';

export const options = {
  insecureSkipTLSVerify: true,
  scenarios: {
    warmup: {
      executor: 'constant-arrival-rate',
      rate: RPS, timeUnit: '1s', duration: WARMUP,
      preAllocatedVUs: 50, maxVUs: 500, tags: { phase: 'warmup' },
    },
    measured: {
      executor: 'constant-arrival-rate',
      rate: RPS, timeUnit: '1s', duration: DURATION, startTime: WARMUP,
      preAllocatedVUs: 50, maxVUs: 500, tags: { phase: 'measured' },
    },
  },
  thresholds: {
    'http_req_duration{phase:measured}': ['p(50)>=0', 'p(95)>=0', 'p(99)>=0'],
    'http_req_failed{phase:measured}': ['rate<0.5'],
  },
  summaryTrendStats: ['p(50)', 'p(95)', 'p(99)', 'p(99.9)', 'max'],
};

const BASE_URL = __ENV.TARGET_URL || 'https://localhost:8443';
const BODY = JSON.stringify({
  subtotal_amount: 1450.75,
  tax_amount: 116.06,
  discount_rate: 0.05,
  item_count: 3,
  user_email: 'load-test@example.test',
  credit_card: '4111111111111111',
  cvv: '123',
  note: 'express delivery',
});

export default function () {
  const response = http.post(`${BASE_URL}/api/v2/financial/orders/checkout`, BODY, {
    headers: { 'Content-Type': 'application/json', Authorization: `Bearer ${__ENV.TOKEN}` },
  });
  // A block is a correct answer here (403); only a server error is a failure.
  check(response, { 'decided': (r) => r.status === 200 || r.status === 403 });
}
