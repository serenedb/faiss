/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <new>
#include <type_traits>
#include <vector>

namespace faiss {

/** Memory functions a caller supplies for the working buffers that grow with
 * the data: a clustering's per-point buffers and SuperKMeans' rotated copy of
 * the training points, and an exhaustive search's distance block and norms.
 * `allocate` returns a block of `size` bytes aligned like operator new, or
 * throws (a null result throws std::bad_alloc); `deallocate` gets every block
 * back with the size it was allocated with. Null functions use operator new
 * and delete.
 */
struct MemoryAllocator {
    void* (*allocate)(void* opaque, size_t size) = nullptr;
    void (*deallocate)(void* opaque, void* ptr, size_t size) = nullptr;
    void* opaque = nullptr;
};

namespace detail {

/// STL allocator over a MemoryAllocator.
template <typename T>
struct MemoryStlAllocator {
    using value_type = T;

    MemoryStlAllocator() noexcept = default;
    explicit MemoryStlAllocator(const MemoryAllocator& memory) noexcept
            : memory(memory) {}
    explicit MemoryStlAllocator(const MemoryAllocator* memory) noexcept
            : memory(memory ? *memory : MemoryAllocator{}) {}
    template <typename U>
    MemoryStlAllocator(const MemoryStlAllocator<U>& other) noexcept
            : memory(other.memory) {}

    T* allocate(size_t n) {
        const size_t bytes = n * sizeof(T);
        if (memory.allocate == nullptr) {
            return static_cast<T*>(::operator new(bytes));
        }
        void* p = memory.allocate(memory.opaque, bytes);
        if (p == nullptr) {
            throw std::bad_alloc();
        }
        return static_cast<T*>(p);
    }

    void deallocate(T* p, size_t n) noexcept {
        if (memory.deallocate == nullptr) {
            ::operator delete(p);
            return;
        }
        memory.deallocate(memory.opaque, p, n * sizeof(T));
    }

    template <typename U>
    bool operator==(const MemoryStlAllocator<U>& other) const noexcept {
        return memory.allocate == other.memory.allocate &&
                memory.deallocate == other.memory.deallocate &&
                memory.opaque == other.memory.opaque;
    }

    MemoryAllocator memory;
};

/// A vector whose storage comes from a MemoryAllocator.
template <typename T>
using AllocatedVector = std::vector<T, MemoryStlAllocator<T>>;

/// An uninitialized array from a MemoryAllocator (null: operator new), for
/// scratch that is written before it is read.
template <typename T>
class AllocatedBuffer {
    static_assert(std::is_trivial_v<T>);

   public:
    AllocatedBuffer(size_t n, const MemoryAllocator* memory)
            : allocator(memory),
              n(n),
              data(n == 0 ? nullptr : allocator.allocate(n)) {}
    ~AllocatedBuffer() {
        if (data != nullptr) {
            allocator.deallocate(data, n);
        }
    }
    AllocatedBuffer(const AllocatedBuffer&) = delete;
    AllocatedBuffer& operator=(const AllocatedBuffer&) = delete;

    T* get() const noexcept {
        return data;
    }
    T& operator[](size_t i) const noexcept {
        return data[i];
    }

   private:
    MemoryStlAllocator<T> allocator;
    size_t n;
    T* data;
};

} // namespace detail
} // namespace faiss
