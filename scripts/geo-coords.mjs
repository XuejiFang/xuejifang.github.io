// Built-in ISO country centroids and major global academic/tech city coordinates [lat, lon].
export const COUNTRY_COORDS = {
  CN: [35.86, 104.19], US: [37.09, -95.71], GB: [55.38, -3.44], SG: [1.35, 103.82],
  HK: [22.32, 114.17], TW: [23.70, 120.96], MO: [22.20, 113.54], JP: [36.20, 138.25],
  KR: [35.91, 127.77], DE: [51.17, 10.45], FR: [46.23, 2.21], CH: [46.82, 8.23],
  CA: [56.13, -106.35], AU: [-25.27, 133.78], IN: [20.59, 78.96], IT: [41.87, 12.57],
  NL: [52.13, 5.29], SE: [60.13, 18.64], ES: [40.46, -3.75], IL: [31.05, 34.85],
  AE: [23.42, 53.85], BR: [-14.24, -51.93], RU: [61.52, 105.32], AT: [47.52, 14.55],
  BE: [50.50, 4.47], DK: [56.26, 9.50], FI: [61.92, 25.75], NO: [60.47, 8.47],
  PL: [51.92, 19.15], PT: [39.40, -8.22], IE: [53.14, -7.69], NZ: [-40.90, 174.89],
  MX: [23.63, -102.55], AR: [-38.42, -63.62], CL: [-35.68, -71.54], CO: [4.57, -74.30],
  MY: [4.21, 101.98], TH: [15.87, 100.99], VN: [14.06, 108.28], ID: [-0.79, 113.92],
  PH: [12.88, 121.77], SA: [23.89, 45.08], TR: [38.96, 35.24], EG: [26.82, 30.80],
  ZA: [-30.56, 22.94], GR: [39.07, 21.82], CZ: [49.82, 15.47], HU: [47.16, 19.50],
  RO: [45.94, 24.97], UA: [48.38, 31.17], PK: [30.38, 69.35], BD: [23.68, 90.36]
};

export const CITY_COORDS = {
  'beijing|CN': [39.90, 116.41], 'hangzhou|CN': [30.27, 120.15], 'shanghai|CN': [31.23, 121.47],
  'shenzhen|CN': [22.54, 114.06], 'guangzhou|CN': [23.13, 113.26], 'nanjing|CN': [32.06, 118.80],
  'hefei|CN': [31.82, 117.23], 'wuhan|CN': [30.59, 114.31], 'chengdu|CN': [30.57, 104.07],
  'xian|CN': [34.34, 108.94], "xi'an|CN": [34.34, 108.94], 'tianjin|CN': [39.34, 117.36],
  'chongqing|CN': [29.56, 106.55], 'suzhou|CN': [31.30, 120.59], 'ningbo|CN': [29.87, 121.54],
  'xiamen|CN': [24.48, 118.09], 'harbin|CN': [45.80, 126.53], 'changsha|CN': [28.23, 112.94],
  'jinan|CN': [36.65, 117.12], 'qingdao|CN': [36.07, 120.38], 'dalian|CN': [38.91, 121.61],
  'zhengzhou|CN': [34.75, 113.62], 'fuzhou|CN': [26.07, 119.30], 'dongguan|CN': [23.02, 113.75],
  'foshan|CN': [23.02, 113.12], 'wuxi|CN': [31.49, 120.31], 'changzhou|CN': [31.81, 119.97],
  'kunming|CN': [25.04, 102.71], 'nanning|CN': [22.82, 108.37], 'guiyang|CN': [26.65, 106.63],
  'taiyuan|CN': [37.87, 112.55], 'shenyang|CN': [41.80, 123.43], 'changchun|CN': [43.82, 125.32],
  'shijiazhuang|CN': [38.04, 114.51], 'nanchang|CN': [28.68, 115.86], 'lanzhou|CN': [36.06, 103.83],
  'zhuhai|CN': [22.27, 113.58], 'wenzhou|CN': [28.00, 120.70], 'jiaxing|CN': [30.75, 120.76],
  'shaoxing|CN': [30.00, 120.59], 'xuzhou|CN': [34.20, 117.28], 'nantong|CN': [31.98, 120.89],
  'yantai|CN': [37.46, 121.45], 'urumqi|CN': [43.83, 87.62], 'haikou|CN': [20.04, 110.20],
  'hong kong|HK': [22.32, 114.17], 'taipei|TW': [25.03, 121.57], 'hsinchu|TW': [24.81, 120.97],
  'taichung|TW': [24.15, 120.67], 'tainan|TW': [22.99, 120.21], 'kaohsiung|TW': [22.63, 120.30],
  'singapore|SG': [1.35, 103.82], 'tokyo|JP': [35.68, 139.69], 'osaka|JP': [34.69, 135.50],
  'kyoto|JP': [35.01, 135.77], 'yokohama|JP': [35.44, 139.64], 'nagoya|JP': [35.18, 136.91],
  'fukuoka|JP': [33.59, 130.40], 'sapporo|JP': [43.06, 141.35], 'sendai|JP': [38.27, 140.87],
  'tsukuba|JP': [36.08, 140.08], 'bangkok|TH': [13.76, 100.50], 'kuala lumpur|MY': [3.14, 101.69],
  'seoul|KR': [37.57, 126.98], 'daejeon|KR': [36.35, 127.38],
  'san francisco|US': [37.77, -122.42], 'san jose|US': [37.34, -121.89], 'palo alto|US': [37.44, -122.14],
  'mountain view|US': [37.39, -122.08], 'sunnyvale|US': [37.37, -122.04], 'santa clara|US': [37.35, -121.95],
  'berkeley|US': [37.87, -122.27], 'los angeles|US': [34.05, -118.24], 'san diego|US': [32.72, -117.16],
  'irvine|US': [33.68, -117.83], 'seattle|US': [47.61, -122.33], 'bellevue|US': [47.61, -122.20],
  'redmond|US': [47.67, -122.12], 'new york|US': [40.71, -74.01], 'boston|US': [42.36, -71.06],
  'cambridge|US': [42.37, -71.11], 'pittsburgh|US': [40.44, -80.00], 'chicago|US': [41.88, -87.63],
  'champaign|US': [40.12, -88.24], 'ann arbor|US': [42.28, -83.74], 'austin|US': [30.27, -97.74],
  'houston|US': [29.76, -95.37], 'dallas|US': [32.78, -96.80], 'atlanta|US': [33.75, -84.39],
  'washington|US': [38.91, -77.04], 'philadelphia|US': [39.95, -75.17], 'princeton|US': [40.36, -74.66],
  'ithaca|US': [42.44, -76.50], 'new haven|US': [41.31, -72.93], 'madison|US': [43.07, -89.40],
  'ashburn|US': [39.04, -77.49], 'columbus|US': [39.96, -83.00], 'boardman|US': [45.84, -119.70],
  'london|GB': [51.51, -0.13], 'oxford|GB': [51.75, -1.26], 'cambridge|GB': [52.21, 0.12],
  'edinburgh|GB': [55.95, -3.19], 'manchester|GB': [53.48, -2.24], 'zurich|CH': [47.37, 8.54],
  'lausanne|CH': [46.52, 6.63], 'geneva|CH': [46.20, 6.14], 'munich|DE': [48.14, 11.58],
  'berlin|DE': [52.52, 13.40], 'frankfurt|DE': [50.11, 8.68], 'tubingen|DE': [48.52, 9.06],
  'tübingen|DE': [48.52, 9.06], 'stuttgart|DE': [48.78, 9.18], 'heidelberg|DE': [49.40, 8.67],
  'paris|FR': [48.86, 2.35], 'amsterdam|NL': [52.37, 4.90], 'delft|NL': [52.01, 4.36],
  'milan|IT': [45.46, 9.19], 'rome|IT': [41.90, 12.50], 'madrid|ES': [40.42, -3.70],
  'barcelona|ES': [41.39, 2.17], 'stockholm|SE': [59.33, 18.07], 'copenhagen|DK': [55.68, 12.57],
  'helsinki|FI': [60.17, 24.94], 'dublin|IE': [53.35, -6.26], 'vienna|AT': [48.21, 16.37],
  'toronto|CA': [43.65, -79.38], 'montreal|CA': [45.50, -73.57], 'vancouver|CA': [49.28, -123.12],
  'waterloo|CA': [43.46, -80.52], 'edmonton|CA': [53.54, -113.49], 'sydney|AU': [-33.87, 151.21],
  'melbourne|AU': [-37.81, 144.96], 'adelaide|AU': [-34.93, 138.60], 'brisbane|AU': [-27.47, 153.03],
  'tel aviv|IL': [32.09, 34.78], 'abu dhabi|AE': [24.45, 54.38], 'dubai|AE': [25.20, 55.27],
  'bengaluru|IN': [12.97, 77.59], 'mumbai|IN': [19.08, 72.88], 'new delhi|IN': [28.61, 77.21],
  'hyderabad|IN': [17.39, 78.49], 'sao paulo|BR': [-23.55, -46.63]
};

export function resolveGeoPoint(countryIdRaw, countryRaw, cityRaw) {
  const countryId = String(countryIdRaw || '').trim().toUpperCase();
  const country = String(countryRaw || '').trim();
  const city = String(cityRaw || '').trim();
  const validCity = city && city !== '(not set)' && city.toLowerCase() !== 'not set';
  const sameAsCountry = validCity && country && city.toLowerCase() === country.toLowerCase();

  if (validCity && !sameAsCountry && countryId) {
    const key = `${city.toLowerCase()}|${countryId}`;
    if (CITY_COORDS[key]) {
      const [lat, lon] = CITY_COORDS[key];
      return { key, label: `${city}, ${country || countryId}`, countryId, country, city, lat, lon };
    }
  }
  if (countryId && COUNTRY_COORDS[countryId]) {
    const [lat, lon] = COUNTRY_COORDS[countryId];
    return {
      key: `country|${countryId}`,
      label: country && country !== '(not set)' ? country : countryId,
      countryId,
      country: country && country !== '(not set)' ? country : countryId,
      city: '',
      lat,
      lon
    };
  }
  return null;
}
