import assert from 'node:assert/strict';
import { mkdtemp, readFile, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import test from 'node:test';
import {
  geoReportRequest,
  readGeoDistribution,
  readViewCount,
  reportRequest,
  updatePageViews,
  yesterdayInTimeZone
} from '../scripts/update-page-views.mjs';

test('query covers historical homepage views without counting other pages or hosts', () => {
  const request = reportRequest();
  assert.deepEqual(request.dateRanges, [{ startDate: '2020-01-01', endDate: 'yesterday' }]);
  assert.deepEqual(request.metrics, [{ name: 'screenPageViews' }]);
  assert.equal(request.dimensionFilter.andGroup.expressions[0].filter.stringFilter.value, 'xuejifang.github.io');
  assert.deepEqual(request.dimensionFilter.andGroup.expressions[1].filter.inListFilter.values, ['/', '/index.html']);
});

test('view counts are parsed as nonnegative safe integers', () => {
  assert.equal(readViewCount({}), 0);
  assert.equal(readViewCount({ rows: [{ metricValues: [{ value: '12' }] }, { metricValues: [{ value: '3' }] }] }), 15);
  assert.throws(() => readViewCount({ rows: [{ metricValues: [{ value: '-1' }] }] }), /invalid/);
});

test('report cutoff uses the GA4 property timezone', () => {
  const now = new Date('2026-09-24T01:00:00Z');
  assert.equal(yesterdayInTimeZone(now, 'Asia/Shanghai'), '2026-09-23');
  assert.equal(yesterdayInTimeZone(now, 'America/Los_Angeles'), '2026-09-22');
});

test('geo distribution maps known cities and falls back to country centroids', () => {
  const req = geoReportRequest();
  assert.equal(req.dimensions.length, 3);
  const geo = readGeoDistribution(
    {
      rows: [
        {
          dimensionValues: [{ value: 'CN' }, { value: 'China' }, { value: 'Hangzhou' }],
          metricValues: [{ value: '50' }, { value: '20' }]
        },
        {
          dimensionValues: [{ value: 'CN' }, { value: 'China' }, { value: '(not set)' }],
          metricValues: [{ value: '15' }, { value: '8' }]
        },
        {
          dimensionValues: [{ value: 'US' }, { value: 'United States' }, { value: 'San Francisco' }],
          metricValues: [{ value: '30' }, { value: '18' }]
        },
        {
          dimensionValues: [{ value: 'SG' }, { value: 'Singapore' }, { value: 'Singapore' }],
          metricValues: [{ value: '20' }, { value: '12' }]
        },
        {
          dimensionValues: [{ value: 'SG' }, { value: 'Singapore' }, { value: '(not set)' }],
          metricValues: [{ value: '5' }, { value: '3' }]
        }
      ]
    },
    '2026-12-12'
  );
  assert.equal(geo.through, '2026-12-12');
  assert.equal(geo.totalCountries, 3);
  assert.equal(geo.countries[0].countryId, 'CN');
  assert.equal(geo.countries[0].views, 65);
  assert.equal(geo.locations[0].label, 'Hangzhou, China');
  assert.deepEqual([geo.locations[0].lat, geo.locations[0].lon], [30.27, 120.15]);
  const sgLocs = geo.locations.filter(loc => loc.countryId === 'SG');
  assert.equal(sgLocs.length, 1);
  assert.equal(sgLocs[0].label, 'Singapore');
  assert.equal(sgLocs[0].views, 25);
});

test('writes aggregate count and optional geo distribution JSON', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'page-views-'));
  const output = join(directory, 'data', 'page-views.json');
  const geoOutput = join(directory, 'data', 'visitor-geo.json');
  const auth = {
    getClient: async () => ({
      request: async request => {
        assert.match(request.url, /properties\/123456:runReport$/);
        if (request.data.dimensions) {
          return {
            data: {
              rows: [
                {
                  dimensionValues: [{ value: 'CN' }, { value: 'China' }, { value: 'Beijing' }],
                  metricValues: [{ value: '42' }, { value: '19' }]
                }
              ]
            }
          };
        }
        return { data: { rows: [{ metricValues: [{ value: '42' }] }], metadata: { timeZone: 'Asia/Shanghai' } } };
      }
    })
  };

  try {
    const result = await updatePageViews({
      propertyId: '123456',
      auth,
      output,
      geoOutput,
      now: new Date('2026-09-24T01:00:00Z')
    });
    assert.deepEqual(result, { views: 42, through: '2026-09-23' });
    assert.deepEqual(JSON.parse(await readFile(output, 'utf8')), result);
    const geoSaved = JSON.parse(await readFile(geoOutput, 'utf8'));
    assert.equal(geoSaved.totalCountries, 1);
    assert.equal(geoSaved.locations[0].label, 'Beijing, China');
  } finally {
    await rm(directory, { recursive: true, force: true });
  }
});
