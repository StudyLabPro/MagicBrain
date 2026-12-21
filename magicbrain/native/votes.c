/* Packed bipolar recall. The optional assembly uses the Linux x86-64 ABI. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdint.h>
#include <string.h>

#if defined(NR_VOTE_ASM) && NR_VOTE_ASM
#if !defined(__linux__) || !defined(__x86_64__) || defined(__ILP32__)
#error "nr_vote_surplus64 requires the Linux x86-64 LP64 ABI"
#endif
#include <cpuid.h>
extern int32_t nr_vote_surplus64(uint64_t x, uint64_t leader, uint64_t known,
                                uint64_t differing, uint32_t threshold);

static int can_vote_asm(void) {
    unsigned int a, b, c, d;
    return __get_cpuid(1, &a, &b, &c, &d) && (c & bit_POPCNT);
}
#else
static int can_vote_asm(void) { return 0; }
#endif

/* Explicit little-endian byte order, including unaligned buffers. */
static inline uint64_t load64(const unsigned char *p) {
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    uint64_t word;
    memcpy(&word, p, sizeof(word));
    return word;
#else
    uint64_t word = 0;
    for (int i = 0; i < 8; ++i)
        word |= (uint64_t)p[i] << (i * 8);
    return word;
#endif
}

static inline uint32_t count64(uint64_t x) {
    x -= (x >> 1) & UINT64_C(0x5555555555555555);
    x = (x & UINT64_C(0x3333333333333333)) + ((x >> 2) & UINT64_C(0x3333333333333333));
    x = (x + (x >> 4)) & UINT64_C(0x0f0f0f0f0f0f0f0f);
    return (uint32_t)((x * UINT64_C(0x0101010101010101)) >> 56);
}

/* CPUID serializes execution, so resolve dispatch once per module instance. */
static int has_asm(PyObject *module) {
    return *(const int *)PyModule_GetState(module);
}

static PyObject *asm_available(PyObject *self, PyObject *unused) {
    (void)unused;
    return PyBool_FromLong(has_asm(self));
}

static PyObject *evaluate(PyObject *self, PyObject *args) {
    PyObject *bank, *observed, *known;
    int use_asm;
    if (!PyArg_ParseTuple(args, "SSSp", &bank, &observed, &known, &use_asm))
        return NULL;
    if (use_asm && !has_asm(self)) {
        PyErr_SetString(PyExc_RuntimeError, "asm requires a Linux x86-64 build and POPCNT");
        return NULL;
    }
    const Py_ssize_t size = PyBytes_GET_SIZE(bank);
    const Py_ssize_t stride = PyBytes_GET_SIZE(observed);
    if (stride <= 0 || stride > PY_SSIZE_T_MAX / 8 || stride % 8 ||
        PyBytes_GET_SIZE(known) != stride || size <= 0 || size % stride) {
        PyErr_SetString(PyExc_ValueError, "invalid packed voting dimensions");
        return NULL;
    }
    const unsigned char *p = (const unsigned char *)PyBytes_AS_STRING(bank);
    const unsigned char *x = (const unsigned char *)PyBytes_AS_STRING(observed);
    const unsigned char *mask = (const unsigned char *)PyBytes_AS_STRING(known);
    const Py_ssize_t rows = size / stride;
    PyObject *errors = PyList_New(rows);
    if (!errors)
        return NULL;
    PyObject *counts = PyList_New(rows);
    if (!counts) {
        Py_DECREF(errors);
        return NULL;
    }
    Py_ssize_t best = PY_SSIZE_T_MAX;
    const unsigned char *leader = p;
    for (Py_ssize_t r = 0; r < rows; ++r) {
        const unsigned char *row = p + r * stride;
        Py_ssize_t cost = 0;
        for (Py_ssize_t k = 0; k < stride; k += 8)
            cost += count64((load64(x+k) ^ load64(row+k)) & load64(mask+k));
        if (cost < best) {
            best = cost;
            leader = row;
        }
        PyObject *value = PyLong_FromSsize_t(cost);
        if (!value)
            goto fail;
        PyList_SET_ITEM(errors, r, value);
    }
    for (Py_ssize_t r = 0; r < rows; ++r) {
        const unsigned char *row = p + r * stride;
        Py_ssize_t support = 0, distance = 0;
        if (row != leader) {
            for (Py_ssize_t k = 0; k < stride; k += 8) {
                const uint64_t a = load64(leader+k), d = a ^ load64(row+k);
                const uint64_t v = load64(x+k), m = load64(mask+k);
                const uint32_t h = count64(d);
                distance += h;
#if defined(NR_VOTE_ASM) && NR_VOTE_ASM
                if (use_asm) {
                    /* Undo each word's zero-budget threshold. Reduce counts,
                       never surpluses. Python applies the global budget once. */
                    const int32_t half = (int32_t)(h / 2);
                    support += nr_vote_surplus64(v, a, m, d, (uint32_t)half) + half;
                    continue;
                }
#endif
                support += count64(~(v ^ a) & m & d);
            }
        }
        PyObject *pair = Py_BuildValue("(nn)", support, distance);
        if (!pair)
            goto fail;
        PyList_SET_ITEM(counts, r, pair);
    }
    return Py_BuildValue("NN", errors, counts);

fail:
    Py_DECREF(errors);
    Py_DECREF(counts);
    return NULL;
}

static PyMethodDef methods[] = {
    {"asm_available", asm_available, METH_NOARGS, "Assembly compiled and POPCNT available."},
    {"evaluate", evaluate, METH_VARARGS, "Visible errors and global pair counts."},
    {NULL, NULL, 0, NULL},
};

static struct PyModuleDef votes = {
    PyModuleDef_HEAD_INIT, "_votes", NULL, sizeof(int), methods, NULL, NULL, NULL, NULL
};

PyMODINIT_FUNC PyInit__votes(void) {
    PyObject *module = PyModule_Create(&votes);
    if (module != NULL)
        *(int *)PyModule_GetState(module) = can_vote_asm();
    return module;
}
