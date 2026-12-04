// SPDX-License-Identifier: MIT
pragma solidity ^0.8.24;

/// @title CarbonXAnchor
/// @notice Append-only registry of Merkle-root checkpoints of the CarbonX trade ledger.
///         The ledger itself stays in the operator's database; this contract only pins a
///         32-byte commitment to it, so that rewriting history afterwards is detectable by anyone.
/// @dev    Deliberately small: no upgrade proxy, no deletion, no way to edit or remove an anchor.
///         Each anchor also extends a hash chain (`chainHash`) so the whole sequence of anchors
///         can be summarised, and compared across nodes, with one value.
contract CarbonXAnchor {
    struct Anchor {
        bytes32 root;        // RFC 6962 Merkle root over ledger blocks 1..headBlock
        bytes32 headHash;    // hash of ledger block `headBlock`
        bytes32 chainHash;   // keccak256(previous chainHash, root, headHash, headBlock, recordCount)
        uint64 headBlock;    // highest ledger block covered
        uint64 recordCount;  // number of ledger blocks covered
        uint64 timestamp;    // block.timestamp when anchored
        uint64 blockNumber;  // block.number when anchored
        address publisher;
    }

    address public owner;
    address public pendingOwner;
    bool public paused;
    mapping(address => bool) public publishers;

    Anchor[] private _anchors;
    mapping(uint64 => uint256) private _indexPlusOneByHead;   // headBlock -> index + 1 (0 = none)

    event Anchored(uint256 indexed index, uint64 indexed headBlock, bytes32 root, bytes32 headHash, uint64 recordCount, bytes32 chainHash, address publisher);
    event PublisherSet(address indexed account, bool allowed);
    event OwnershipTransferStarted(address indexed from, address indexed to);
    event OwnershipTransferred(address indexed from, address indexed to);
    event Paused(address indexed by);
    event Unpaused(address indexed by);

    error NotOwner();
    error NotPublisher();
    error IsPaused();
    error ZeroValue();
    error NotAdvancing(uint64 lastHeadBlock, uint64 headBlock);
    error CountNotAdvancing(uint64 lastCount, uint64 recordCount);
    error CountExceedsHead(uint64 recordCount, uint64 headBlock);
    error NotPendingOwner();
    error NoSuchAnchor(uint256 index);

    modifier onlyOwner() {
        if (msg.sender != owner) revert NotOwner();
        _;
    }

    modifier onlyPublisher() {
        if (!publishers[msg.sender]) revert NotPublisher();
        _;
    }

    constructor() {
        owner = msg.sender;
        publishers[msg.sender] = true;
        emit OwnershipTransferred(address(0), msg.sender);
        emit PublisherSet(msg.sender, true);
    }

    // ------------------------------------------------------------------ writing
    function anchor(bytes32 root, uint64 headBlock, bytes32 headHash, uint64 recordCount)
        external
        onlyPublisher
        returns (uint256 index)
    {
        if (paused) revert IsPaused();
        if (root == bytes32(0) || headHash == bytes32(0) || headBlock == 0 || recordCount == 0) revert ZeroValue();
        if (recordCount > headBlock) revert CountExceedsHead(recordCount, headBlock);

        bytes32 prevChain;
        index = _anchors.length;
        if (index > 0) {
            Anchor storage last = _anchors[index - 1];
            if (headBlock <= last.headBlock) revert NotAdvancing(last.headBlock, headBlock);
            if (recordCount <= last.recordCount) revert CountNotAdvancing(last.recordCount, recordCount);
            prevChain = last.chainHash;
        }
        bytes32 newChain = keccak256(abi.encodePacked(prevChain, root, headHash, headBlock, recordCount));
        _anchors.push(Anchor(root, headHash, newChain, headBlock, recordCount, uint64(block.timestamp), uint64(block.number), msg.sender));
        _indexPlusOneByHead[headBlock] = index + 1;
        emit Anchored(index, headBlock, root, headHash, recordCount, newChain, msg.sender);
    }

    // ------------------------------------------------------------------ reading
    function count() external view returns (uint256) {
        return _anchors.length;
    }

    function get(uint256 index) external view returns (Anchor memory) {
        if (index >= _anchors.length) revert NoSuchAnchor(index);
        return _anchors[index];
    }

    function latest() external view returns (Anchor memory) {
        if (_anchors.length == 0) revert NoSuchAnchor(0);
        return _anchors[_anchors.length - 1];
    }

    /// @notice Index of the anchor whose headBlock is exactly `headBlock`, if any.
    function indexOfHead(uint64 headBlock) external view returns (bool found, uint256 index) {
        uint256 p = _indexPlusOneByHead[headBlock];
        return (p != 0, p == 0 ? 0 : p - 1);
    }

    /// @notice True iff an anchor exists for `headBlock` with exactly this root and head hash.
    function verify(bytes32 root, uint64 headBlock, bytes32 headHash) external view returns (bool ok, uint256 index) {
        uint256 p = _indexPlusOneByHead[headBlock];
        if (p == 0) return (false, 0);
        Anchor storage a = _anchors[p - 1];
        return (a.root == root && a.headHash == headHash, p - 1);
    }

    /// @notice Hash chain over every anchor so far (zero if there are none).
    function chainHash() external view returns (bytes32) {
        return _anchors.length == 0 ? bytes32(0) : _anchors[_anchors.length - 1].chainHash;
    }

    // ------------------------------------------------------------------ administration
    function setPublisher(address account, bool allowed) external onlyOwner {
        if (account == address(0)) revert ZeroValue();
        publishers[account] = allowed;
        emit PublisherSet(account, allowed);
    }

    function pause() external onlyOwner {
        paused = true;
        emit Paused(msg.sender);
    }

    function unpause() external onlyOwner {
        paused = false;
        emit Unpaused(msg.sender);
    }

    /// @dev Two-step hand-over so ownership cannot be sent to a wrong address by mistake.
    function transferOwnership(address to) external onlyOwner {
        if (to == address(0)) revert ZeroValue();
        pendingOwner = to;
        emit OwnershipTransferStarted(owner, to);
    }

    function acceptOwnership() external {
        if (msg.sender != pendingOwner) revert NotPendingOwner();
        emit OwnershipTransferred(owner, msg.sender);
        owner = msg.sender;
        pendingOwner = address(0);
    }
}
