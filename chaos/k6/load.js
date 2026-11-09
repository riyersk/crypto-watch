// Load for the chaos suite (chaos/run.py): live /predict and /health on staging,
// through Nginx, at a fixed arrival rate. A fixed rate (not a fixed number of
// users) means a slow server can't hide behind fewer requests: requests k6
// couldn't send in time show up as dropped_iterations.
//
//   BASE_URL     e.g. http://172.31.x.x (staging's private IP)
//   RATE         /predict requests per second (default 10); /health gets a quarter of it
//   DURATION     e.g. 90s
//   SUMMARY      where to write the JSON summary (default /results/summary.json)
import http from 'k6/http';
import { check } from 'k6';

const BASE_URL = __ENV.BASE_URL;
const RATE = parseInt(__ENV.RATE || '10', 10);
const DURATION = __ENV.DURATION || '90s';

export const options = {
  scenarios: {
    predict: {
      executor: 'constant-arrival-rate',
      exec: 'predict',
      rate: RATE,
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: Math.max(10, RATE * 2),
      maxVUs: Math.max(50, RATE * 10),
    },
    health: {
      executor: 'constant-arrival-rate',
      exec: 'health',
      rate: Math.max(1, Math.floor(RATE / 4)),
      timeUnit: '1s',
      duration: DURATION,
      preAllocatedVUs: 5,
      maxVUs: 20,
    },
  },
  // No pass/fail here (chaos/run.py judges each scenario); these thresholds only
  // make k6 report the per-endpoint numbers.
  thresholds: {
    'http_req_duration{endpoint:predict}': ['p(99)<1000000'],
    'http_req_failed{endpoint:predict}': ['rate<=1'],
    'http_req_duration{endpoint:health}': ['p(99)<1000000'],
  },
  summaryTrendStats: ['avg', 'p(50)', 'p(95)', 'p(99)', 'max'],
};

const params = (endpoint) => ({ tags: { endpoint }, timeout: '10s' });

export function predict() {
  // No body: the live window from Redis, as users of the live endpoint call it.
  const res = http.post(`${BASE_URL}/predict`, null, params('predict'));
  check(res, { 'predict 200': (r) => r.status === 200 });
}

export function health() {
  const res = http.get(`${BASE_URL}/health`, params('health'));
  check(res, { 'health 200': (r) => r.status === 200 });
}

export function handleSummary(data) {
  return { [__ENV.SUMMARY || '/results/summary.json']: JSON.stringify(data) };
}
