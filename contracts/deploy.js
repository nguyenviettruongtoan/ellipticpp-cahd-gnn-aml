const fs = require("node:fs");
const solc = require("solc");
const ethers = require("ethers");

async function deploy(signer) {
  const file = "AMLRiskOracle.sol";
  const content = fs.readFileSync(__dirname + "/" + file, "utf8");
  const output = JSON.parse(solc.compile(JSON.stringify({
    language: "Solidity",
    sources: { [file]: { content } },
    settings: { outputSelection: { "*": { "*": ["abi", "evm.bytecode"] } } }
  })));
  if (!output.contracts) throw new Error(JSON.stringify(output.errors));
  const artifact = output.contracts[file].AMLRiskOracle;
  const factory = new ethers.ContractFactory(artifact.abi, artifact.evm.bytecode.object, signer);
  return (await factory.deploy()).waitForDeployment();
}

async function main() {
  const provider = new ethers.JsonRpcProvider(process.env.SEPOLIA_RPC_URL);
  if ((await provider.getNetwork()).chainId !== 11155111n) throw Error("Expected Sepolia");
  const oracle = await deploy(new ethers.Wallet(process.env.DEPLOYER_KEY, provider));
  console.log(await oracle.getAddress());
}

if (require.main === module) main().catch(err => {
  console.error(err.code || "Deployment failed");
  process.exitCode = 1;
});
module.exports = deploy;
