# Study Notes: Search & Sorting

A quick handwritten reference sheet covering **binary search**, **merge sort**, and basic asymptotic growth.

## 1. Binary Search

Binary search divides a sorted array in half at every step:

- Requires the input array to be sorted in ascending order.
- Time complexity: **O(log n)** worst case, *O(1)* best case.
- Space complexity: `O(1)` iterative, `O(log n)` recursive.

> Key insight: each comparison removes half of the remaining search interval, giving h = ⌊log₂ n⌋ steps.

## 2. Complexity Summary

| Algorithm | Best | Average | Worst | Extra Space |
| --- | --- | --- | --- | --- |
| Binary Search | O(1) | O(log n) | O(log n) | O(1) |
| Insertion Sort | O(n) | O(n²) | O(n²) | O(1) |
| Merge Sort | O(n log n) | O(n log n) | O(n log n) | O(n) |

---

### Recurrence Note

Merge sort obeys T(n) = 2T(n/2) + n, while simple nested loops yield T(n) = n² and T(n) = n³.
