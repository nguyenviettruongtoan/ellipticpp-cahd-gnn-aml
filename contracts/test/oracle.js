const assert = require("node:assert/strict");
const ethers = require("ethers");
const hre = require("hardhat");
const deploy = require("../deploy");

describe("Risk proof lifecycle", function () {
  it("validates publication, score, threshold, expiry and epoch", async function () {
    const provider = new ethers.BrowserProvider(hre.network.provider);
    const owner = await provider.getSigner();
    const user = await provider.getSigner(1);
    const oracle = await deploy(owner);
    const expires = (await provider.getBlock("latest")).timestamp + 300;
    const leaf = (addr, score) => ethers.keccak256(ethers.AbiCoder.defaultAbiCoder().encode(
      ["uint256","address","uint256","address","uint16","uint64"],
      [31337, oracle.target, 1, addr, score, expires]
    ));
    const high = leaf(user.address, 8000);
    const low = leaf(owner.address, 7999);
    const root = ethers.keccak256(ethers.concat([high, low].sort()));
    await assert.rejects(oracle.connect(user).publish(root));
    await oracle.publish(root);
    await assert.rejects(oracle.submit(user.address, 9999, expires, [low]));
    await oracle.connect(user).submit(user.address, 8000, expires, [low]);
    await oracle.submit(owner.address, 7999, expires, [high]);
    assert.equal(await oracle.isHighRiskAddress(user.address), true);
    assert.equal(await oracle.isHighRiskAddress(owner.address), false);
    const snapshot = await provider.send("evm_snapshot", []);
    await provider.send("evm_increaseTime", [301]);
    await provider.send("evm_mine", []);
    assert.equal(await oracle.isHighRiskAddress(user.address), false);
    await provider.send("evm_revert", [snapshot]);
    await oracle.publish(low);
    assert.equal(await oracle.isHighRiskAddress(user.address), false);
    await assert.rejects(oracle.submit(user.address, 8000, expires, [low]));
  });
});
