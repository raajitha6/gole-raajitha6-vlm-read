
import * as g from "@gole-number-system/gole-core";
import fs from "fs";
const symbols = {}; for (let n = 0; n < 100; n++) { const k = String(n).padStart(2,"0"); symbols[k] = g.toGolePUA(k); }
const vectors = ["0","7","123","123456","06012341","9999999","12345678901234567890"].map(v =>
  ({v, gole: g.toGole(v), pairs: g.golePairs(v), count: g.goleCount(v), pua: g.toGolePUA(v)}));
fs.writeFileSync("gole_vectors.json", JSON.stringify({symbols, vectors}));
