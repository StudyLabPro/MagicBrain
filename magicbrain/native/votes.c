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

/* One pass over an exact list. No coercions or user callbacks while
   holding borrowed references. All high padding bits stay zero. */
static PyObject *pack(PyObject *self, PyObject *bits) {
    (void)self;
    PyObject *positive = NULL, *known = NULL;
    if (!PyList_CheckExact(bits) || PyList_GET_SIZE(bits) == 0)
        goto invalid;
    const Py_ssize_t width = PyList_GET_SIZE(bits);
    const Py_ssize_t stride = ((width - 1) / 64 + 1) * 8;
    positive = PyBytes_FromStringAndSize(NULL, stride);
    if (!positive)
        return NULL;
    known = PyBytes_FromStringAndSize(NULL, stride);
    if (!known) {
        Py_DECREF(positive);
        return NULL;
    }
    unsigned char *x = (unsigned char *)PyBytes_AS_STRING(positive);
    unsigned char *m = (unsigned char *)PyBytes_AS_STRING(known);
    memset(x, 0, stride);
    memset(m, 0, stride);
    for (Py_ssize_t i = 0; i < width; ++i) {
        PyObject *item = PyList_GET_ITEM(bits, i);
        if (!PyLong_CheckExact(item))
            goto invalid;
        int overflow;
        const long value = PyLong_AsLongAndOverflow(item, &overflow);
        if (overflow || value < -1 || value > 1)
            goto invalid;
        if (value) {
            const unsigned char bit = (unsigned char)(1u << (i % 8));
            m[i / 8] |= bit;
            if (value > 0)
                x[i / 8] |= bit;
        }
    }
    return Py_BuildValue("NN", positive, known);

invalid:
    Py_XDECREF(positive);
    Py_XDECREF(known);
    PyErr_SetString(PyExc_ValueError, "observed must be a nonempty list of -1, 0 or 1");
    return NULL;
}

/* The full path always traverses every row and returns exact diagnostics.
   The decision path may stop as soon as the result is forced. */
static PyObject *vote(PyObject *self, PyObject *args, int decision_only) {
    PyObject *bank, *observed, *known;
    int use_asm;
    Py_ssize_t budget = 0;
    if (decision_only) {
        if (!PyArg_ParseTuple(args, "SSSpn:decide", &bank, &observed, &known,
                              &use_asm, &budget))
            return NULL;
        if (budget < 0) {
            PyErr_SetString(PyExc_ValueError, "negative error budget");
            return NULL;
        }
    } else if (!PyArg_ParseTuple(args, "SSSp:evaluate", &bank, &observed, &known,
                                 &use_asm)) {
        return NULL;
    }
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
    PyObject *errors = NULL, *counts = NULL;
    if (decision_only) {
        if (rows == 1)
            return PyLong_FromLong(0);
        /* Also bounds 2 * budget below the padded width. */
        if (budget >= stride * 4)
            Py_RETURN_NONE;
    } else {
        errors = PyList_New(rows);
        if (!errors)
            return NULL;
        counts = PyList_New(rows);
        if (!counts)
            goto fail;
    }

    /* Amortize bound checks over a cache-line-sized group of words.
       Short rows and full reports take a single uninterrupted pass. */
    const Py_ssize_t block = decision_only && stride > 64 ? 64 : stride;
    Py_ssize_t best = PY_SSIZE_T_MAX, winner = 0;
    int tied = 0;
    for (Py_ssize_t r = 0; r < rows; ++r) {
        const unsigned char *row = p + r * stride;
        Py_ssize_t cost = 0;
        for (Py_ssize_t start = 0; start < stride; start += block) {
            const Py_ssize_t end = start + block < stride ? start + block : stride;
            for (Py_ssize_t k = start; k < end; k += 8)
                cost += count64((load64(x+k) ^ load64(row+k)) & load64(mask+k));
            if (decision_only && cost > best)
                break;
        }
        if (cost < best) {
            best = cost;
            winner = r;
            tied = 0;
        } else if (cost == best) {
            tied = 1;
        }
        if (!decision_only) {
            PyObject *value = PyLong_FromSsize_t(cost);
            if (!value)
                goto fail;
            PyList_SET_ITEM(errors, r, value);
        }
    }
    /* Only the final tie matters. Equal visible costs imply that support
       for either tied row is at most half their total distance. */
    if (decision_only && tied)
        Py_RETURN_NONE;
    const unsigned char *leader = p + winner * stride;
    for (Py_ssize_t r = 0; r < rows; ++r) {
        const unsigned char *row = p + r * stride;
        Py_ssize_t support = 0, distance = 0;
        if (row != leader) {
            for (Py_ssize_t start = 0; start < stride; start += block) {
                const Py_ssize_t end = start + block < stride ? start + block : stride;
                for (Py_ssize_t k = start; k < end; k += 8) {
                    const uint64_t a = load64(leader+k), d = a ^ load64(row+k);
                    const uint64_t v = load64(x+k), m = load64(mask+k);
                    const uint32_t h = count64(d);
                    distance += h;
#if defined(NR_VOTE_ASM) && NR_VOTE_ASM
                    if (use_asm) {
                        /* Undo the local threshold before applying the global one. */
                        const int32_t half = (int32_t)(h / 2);
                        support += nr_vote_surplus64(v, a, m, d, (uint32_t)half) + half;
                    } else
#endif
                    {
                        support += count64(~(v ^ a) & m & d);
                    }
                }
                if (decision_only) {
                    /* Each unread bit changes the gap by at most one. Both
                       bounds fit in [-stride*8, stride*8], including padding. */
                    const Py_ssize_t rest = (stride - end) * 8;
                    const Py_ssize_t gap = support - (distance - support);
                    if (gap + rest <= 2 * budget)
                        Py_RETURN_NONE;
                    if (gap - rest > 2 * budget)
                        break;
                }
            }
        }
        if (!decision_only) {
            PyObject *pair = Py_BuildValue("(nn)", support, distance);
            if (!pair)
                goto fail;
            PyList_SET_ITEM(counts, r, pair);
        }
    }
    if (decision_only)
        return PyLong_FromSsize_t(winner);
    return Py_BuildValue("NN", errors, counts);

fail:
    Py_XDECREF(errors);
    Py_XDECREF(counts);
    return NULL;
}

static PyObject *evaluate(PyObject *self, PyObject *args) {
    return vote(self, args, 0);
}

static PyObject *decide(PyObject *self, PyObject *args) {
    return vote(self, args, 1);
}

/* Query planning over the counts returned by evaluate. If no shortcut is
   justified, Python performs the exact arbitrary-precision mean comparisons.
   No path from this routine can directly certify a class. */
static PyObject *plan(PyObject *self, PyObject *args) {
    (void)self;
    PyObject *errors, *counts, *groups;
    Py_ssize_t anchor, threshold;
    int adaptive;
    if (!PyArg_ParseTuple(args, "O!O!Snnp:plan", &PyList_Type, &errors,
                          &PyList_Type, &counts, &groups, &anchor,
                          &threshold, &adaptive))
        return NULL;
    const Py_ssize_t rows = PyList_GET_SIZE(errors);
    if (anchor < 0 || anchor >= rows || threshold < 0 ||
        PyList_GET_SIZE(counts) != rows || PyBytes_GET_SIZE(groups) != rows)
        goto invalid;
    PyObject *minimum = PyList_GET_ITEM(errors, anchor);
    if (!PyLong_CheckExact(minimum))
        goto invalid;
    const Py_ssize_t best = PyLong_AsSsize_t(minimum);
    if (best < 0)
        goto invalid;
    const unsigned char *classes = (const unsigned char *)PyBytes_AS_STRING(groups);
    Py_ssize_t scores[16], indices[16];
    int used = 0, first = -1, blocked = 0;
    for (Py_ssize_t r = 0; r < rows; ++r) {
        PyObject *pair = PyList_GET_ITEM(counts, r);
        PyObject *err = PyList_GET_ITEM(errors, r);
        if (!PyTuple_CheckExact(pair) || PyTuple_GET_SIZE(pair) != 2 ||
            !PyLong_CheckExact(PyTuple_GET_ITEM(pair, 0)) ||
            !PyLong_CheckExact(PyTuple_GET_ITEM(pair, 1)) || !PyLong_CheckExact(err))
            goto invalid;
        const Py_ssize_t s = PyLong_AsSsize_t(PyTuple_GET_ITEM(pair, 0));
        const Py_ssize_t h = PyLong_AsSsize_t(PyTuple_GET_ITEM(pair, 1));
        const Py_ssize_t cost = PyLong_AsSsize_t(err);
        if (s < 0 || h < s || cost < best || cost - best > s)
            goto invalid;
        const Py_ssize_t t = s - (cost - best);
        if (t > h - s)
            goto invalid;

        /* h-2s fits even at PY_SSIZE_T_MAX. With threshold=ceil(log2
           largest group size)), two distinct witness groups preclude both
           interval tests. See ScreenBounds.lean. */
        const Py_ssize_t score = (h - s) - s;
        if (score >= threshold) {
            if (first < 0)
                first = classes[r];
            else if (first != classes[r])
                blocked = 1;
        }
        /* For budget zero, keep the strongest 16 rivals with unread
           differences. Insertion in row order preserves all tie breaks. */
        if (!adaptive || classes[r] == classes[anchor] || t == h - s)
            continue;
        if (used == 16 && score <= scores[15])
            continue;
        int j = used < 16 ? used++ : 15;
        while (j > 0 && scores[j-1] < score) {
            scores[j] = scores[j-1];
            indices[j] = indices[j-1];
            --j;
        }
        scores[j] = score;
        indices[j] = r;
    }
    if (!blocked)
        Py_RETURN_NONE;
    PyObject *result = PyTuple_New(used);
    if (!result)
        return NULL;
    for (int j = 0; j < used; ++j) {
        PyObject *value = PyLong_FromSsize_t(indices[j]);
        if (!value) {
            Py_DECREF(result);
            return NULL;
        }
        PyTuple_SET_ITEM(result, j, value);
    }
    return result;

invalid:
    if (!PyErr_Occurred())
        PyErr_SetString(PyExc_ValueError, "invalid active class counters");
    return NULL;
}

static PyMethodDef methods[] = {
    {"plan", plan, METH_VARARGS, "Screen unresolved class votes and rank rivals."},
    {"asm_available", asm_available, METH_NOARGS, "Assembly compiled and POPCNT available."},
    {"pack", pack, METH_O, "Validate a list and pack positive and visible masks."},
    {"decide", decide, METH_VARARGS, "Return a certified index or None."},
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
