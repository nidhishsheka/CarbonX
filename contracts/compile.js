// Compile CarbonXAnchor.sol with solc-js and write build/CarbonXAnchor.json (abi + bytecode + metadata).
// Usage: npm i solc@0.8.28 && node contracts/compile.js
const fs = require("fs"), path = require("path"), crypto = require("crypto");
const solc = require("solc");
const src = fs.readFileSync(path.join(__dirname, "CarbonXAnchor.sol"), "utf8");
const input = {
  language: "Solidity", sources: { "CarbonXAnchor.sol": { content: src } },
  settings: { optimizer: { enabled: true, runs: 200 }, evmVersion: "paris", outputSelection: { "*": { "*": ["abi", "evm.bytecode.object", "evm.deployedBytecode.object"] } } },
};
const out = JSON.parse(solc.compile(JSON.stringify(input)));
const errs = (out.errors || []);
errs.forEach(e => console.error(e.formattedMessage));
if (errs.some(e => e.severity === "error")) process.exit(1);
const c = out.contracts["CarbonXAnchor.sol"].CarbonXAnchor;
const art = { contract: "CarbonXAnchor", compiler: solc.version(), evmVersion: "paris", optimizer: { enabled: true, runs: 200 },
  source_sha256: crypto.createHash("sha256").update(src).digest("hex"), abi: c.abi,
  bytecode: "0x" + c.evm.bytecode.object, deployedBytecode: "0x" + c.evm.deployedBytecode.object };
fs.mkdirSync(path.join(__dirname, "build"), { recursive: true });
fs.writeFileSync(path.join(__dirname, "build", "CarbonXAnchor.json"), JSON.stringify(art, null, 1));
console.log("ok", art.compiler, "bytes:", (art.deployedBytecode.length - 2) / 2, "sha256:", art.source_sha256.slice(0, 16));
