# ex11 — Bug hunt

**Prerequisites:** all of docs/01–03; [cheatsheet "Debug" table](../../docs/cheatsheet.md#debug)

Six functions, each with a classic bug. Fix them with minimal changes and don't change any signatures.

```bash
./check.sh 11
./check.sh -m 11    # memcheck points at out-of-bounds accesses
./check.sh -r 11    # racecheck points at the exact lines of shared-memory races
```

<details><summary>Hints (one per bug, try without them first)</summary>

1. What do threads with `i >= n` do?
2. Compute `i` for block 1, thread 0 by hand.
3. Who writes `s[255 - t]`, and when?
4. Two threads read `*count == 5` at the same time…
5. Two bugs: how many blocks for n = 1000? What unit does `cudaMemcpy` use?
6. Compare with ex09 Part B, line by line.

</details>
