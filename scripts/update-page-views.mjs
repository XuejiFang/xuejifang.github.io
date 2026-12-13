import { GoogleAuth } from 'google-auth-library';
import { mkdir, writeFile } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { resolveGeoPoint } from './geo-coords.mjs';

const HOSTNAME = 'xuejifang.github.io';
const OUTPUT = 'data/page-views.json';
const GEO_OUTPUT = 'data/visitor-geo.json';

function hostPageFilter() {
  return {
    andGroup: {
      expressions: [
        { filter: { fieldName: 'hostName', stringFilter: { matchType: 'EXACT', value: HOSTNAME } } },
        { filter: { fieldName: 'pagePath', inListFilter: { values: ['/', '/index.html'] } } }
      ]
    }
  };
}

export function reportRequest() {
  return {
    dateRanges: [{ startDate: '2020-01-01', endDate: 'yesterday' }],
    metrics: [{ name: 'screenPageViews' }],
    dimensionFilter: hostPageFilter()
  };
}

export function geoReportRequest() {
  return {
    dateRanges: [{ startDate: '2020-01-01', endDate: 'yesterday' }],
    dimensions: [{ name: 'countryId' }, { name: 'country' }, { name: 'city' }],
    metrics: [{ name: 'screenPageViews' }, { name: 'activeUsers' }],
    dimensionFilter: hostPageFilter(),
    orderBys: [{ metric: { metricName: 'screenPageViews' }, desc: true }],
    limit: 250
  };
}

export function readViewCount(report) {
  return (report.rows || []).reduce((total, row) => {
    const value = row.metricValues?.[0]?.value;
    if (!/^\d+$/.test(value || '')) throw new Error('GA4 returned an invalid view count');
    const next = total + Number(value);
    if (!Number.isSafeInteger(next)) throw new Error('GA4 view count exceeds safe integer range');
    return next;
  }, 0);
}

export function readGeoDistribution(report, through) {
  const countryMap = new Map();
  const pointMap = new Map();

  for (const row of report.rows || []) {
    const countryId = row.dimensionValues?.[0]?.value || '';
    const country = row.dimensionValues?.[1]?.value || '';
    const city = row.dimensionValues?.[2]?.value || '';
    const viewsStr = row.metricValues?.[0]?.value || '0';
    const usersStr = row.metricValues?.[1]?.value || '0';
    if (!/^\d+$/.test(viewsStr) || !/^\d+$/.test(usersStr)) continue;
    const views = Number(viewsStr);
    const users = Number(usersStr);
    if (views < 1) continue;

    if (countryId && countryId !== '(not set)') {
      const prevC = countryMap.get(countryId) || {
        countryId,
        country: country && country !== '(not set)' ? country : countryId,
        views: 0,
        users: 0
      };
      prevC.views += views;
      prevC.users += users;
      countryMap.set(countryId, prevC);
    }

    const pt = resolveGeoPoint(countryId, country, city);
    if (pt) {
      const prevP = pointMap.get(pt.key) || {
        label: pt.label,
        countryId: pt.countryId,
        country: pt.country,
        city: pt.city,
        lat: pt.lat,
        lon: pt.lon,
        views: 0,
        users: 0
      };
      prevP.views += views;
      prevP.users += users;
      pointMap.set(pt.key, prevP);
    }
  }

  const countries = Array.from(countryMap.values()).sort((a, b) => b.views - a.views);
  const locations = Array.from(pointMap.values()).sort((a, b) => b.views - a.views).slice(0, 80);

  return {
    through,
    totalCountries: countries.length,
    countries: countries.slice(0, 20),
    locations
  };
}

export function yesterdayInTimeZone(now, timeZone) {
  const parts = new Intl.DateTimeFormat('en-US', {
    timeZone,
    year: 'numeric',
    month: '2-digit',
    day: '2-digit'
  }).formatToParts(now);
  const part = type => parts.find(item => item.type === type)?.value;
  const today = Date.UTC(Number(part('year')), Number(part('month')) - 1, Number(part('day')));
  return new Date(today - 86400000).toISOString().slice(0, 10);
}

export async function updatePageViews({
  propertyId,
  auth,
  output = OUTPUT,
  geoOutput = null,
  now = new Date()
}) {
  if (!/^\d+$/.test(propertyId || '')) throw new Error('Set GA4_PROPERTY_ID to the numeric GA4 property ID');

  const client = await auth.getClient();
  const url = `https://analyticsdata.googleapis.com/v1beta/properties/${propertyId}:runReport`;
  const response = await client.request({
    url,
    method: 'POST',
    data: reportRequest()
  });
  const report = response.data;
  const through = yesterdayInTimeZone(now, report.metadata?.timeZone || 'UTC');
  const result = {
    views: readViewCount(report),
    through
  };

  await mkdir(dirname(output), { recursive: true });
  await writeFile(output, `${JSON.stringify(result, null, 2)}\n`);

  if (geoOutput) {
    const geoResp = await client.request({
      url,
      method: 'POST',
      data: geoReportRequest()
    });
    const geoResult = readGeoDistribution(geoResp.data || {}, through);
    await mkdir(dirname(geoOutput), { recursive: true });
    await writeFile(geoOutput, `${JSON.stringify(geoResult, null, 2)}\n`);
  }

  return result;
}

if (process.argv[1] && resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  const rawCreds = (process.env.GA4_SERVICE_ACCOUNT_JSON || process.env.GA4_CREDENTIALS_JSON || '').trim();
  const auth = new GoogleAuth({
    ...(rawCreds ? { credentials: JSON.parse(rawCreds) } : {}),
    scopes: ['https://www.googleapis.com/auth/analytics.readonly']
  });
  updatePageViews({ propertyId: process.env.GA4_PROPERTY_ID, auth, output: OUTPUT, geoOutput: GEO_OUTPUT })
    .then(result => console.log(`Updated page views (${result.views}) & visitor geo distribution through ${result.through}`))
    .catch(error => {
      console.error(error.message);
      process.exitCode = 1;
    });
}
