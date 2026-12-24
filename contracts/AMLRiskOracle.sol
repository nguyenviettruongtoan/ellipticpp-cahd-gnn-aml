// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/// @notice The controller verifies evidence off-chain. Each new root invalidates old scores.
contract AMLRiskOracle {
    address public immutable controller;
    uint16 public constant HIGH_RISK = 8000;
    bytes32 public root;
    uint256 public epoch;
    struct Record {
        uint16 bps;
        uint64 expires;
        uint256 epoch;
    }
    mapping(address => Record) public records;

    event RootUpdated(uint256 indexed epoch, bytes32 indexed root);
    event RiskUpdated(address indexed account, uint256 indexed epoch, uint16 bps, uint64 expires);
    error Unauthorized();
    error InvalidRecord();

    constructor() {
        controller = msg.sender;
    }

    function publish(bytes32 next) external {
        if (msg.sender != controller) revert Unauthorized();
        if (next == bytes32(0)) revert InvalidRecord();
        root = next;
        emit RootUpdated(++epoch, next);
    }

    /// @dev Sorted-pair Merkle proof. Leaves bind chain, deployment and publication number.
    function submit(address account, uint16 bps, uint64 expires, bytes32[] calldata proof) external {
        if (account == address(0) || bps > 10000 || expires <= block.timestamp || epoch == 0)
            revert InvalidRecord();
        bytes32 hash = keccak256(abi.encode(block.chainid, address(this), epoch, account, bps, expires));
        for (uint256 i; i < proof.length; ++i) {
            bytes32 sibling = proof[i];
            hash = hash < sibling
                ? keccak256(abi.encodePacked(hash, sibling))
                : keccak256(abi.encodePacked(sibling, hash));
        }
        if (hash != root) revert InvalidRecord();
        records[account] = Record(bps, expires, epoch);
        emit RiskUpdated(account, epoch, bps, expires);
    }

    function isHighRiskAddress(address account) external view returns (bool) {
        Record memory r = records[account];
        return r.epoch == epoch && r.expires > block.timestamp && r.bps >= HIGH_RISK;
    }
}
