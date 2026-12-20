// Copyright 2026 Kashyap Rajpal
// SPDX-License-Identifier: Apache-2.0

#include "sabercat/obj_reader.h"

#include <glm/glm.hpp>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>

#if defined(__APPLE__)
#include <locale.h>
#include <xlocale.h>
#endif

#include "asset_path.h"
#include "image_decoder.h"

namespace sabercat
{

namespace fs = std::filesystem;

namespace
{

constexpr uint32_t kNone = 0xFFFFFFFFu;
constexpr uint64_t kMaxLineBytes = 1ull << 20;
constexpr uint64_t kMaxMtlBytes = 64ull << 20;
constexpr int64_t kIndexMagnitudeLimit = int64_t{1} << 31;
// Operations spent on blocking tests per polygon before falling back to a fan. It
// bounds the cubic worst case of ear clipping on hostile 1024-gons.
constexpr uint64_t kEarClipBudget = 1ull << 22;
constexpr uint64_t kMaxAddressableVertices = 0xFFFFFFFEull;
constexpr uint64_t kMaxAddressableCorners = 0xFFFFFFFEull;
constexpr uint64_t kMaxAddressableIndices = 0xFFFFFFFFull;

// Where a message points. A line of 0 means the message is not tied to one line.
struct Where
{
    const std::string * label;
    uint64_t line;
};

std::string describe(Where where, const std::string & what)
{
    std::string text = "ObjReader: ";
    if (where.line != 0)
    {
        text += "line " + std::to_string(where.line) + ": ";
    }
    text += what;
    text += ": ";
    text += *where.label;
    return text;
}

[[noreturn]] void fail(Where where, const std::string & what)
{
    throw std::runtime_error(describe(where, what));
}

fs::path utf8Path(const std::string & text)
{
    // assign() rather than the (pointer, size) constructor: clang with libstdc++ 12 leaves
    // basic_string<char8_t>::_M_construct<const char8_t *> unresolved at link time.
    std::u8string utf8;
    utf8.assign(reinterpret_cast<const char8_t *>(text.data()), text.size());
    return fs::path(utf8);
}

// ---------------------------------------------------------------------------
// Text handling
// ---------------------------------------------------------------------------

bool isBlank(char c)
{
    return c == ' ' || c == '\t' || c == '\v' || c == '\f';
}

std::string_view trimmed(std::string_view text)
{
    while (!text.empty() && isBlank(text.front()))
    {
        text.remove_prefix(1);
    }
    while (!text.empty() && isBlank(text.back()))
    {
        text.remove_suffix(1);
    }
    return text;
}

// Takes the next blank-separated token from rest. Returns false when none is left.
bool nextToken(std::string_view & rest, std::string_view & token)
{
    std::size_t begin = 0;
    while (begin < rest.size() && isBlank(rest[begin]))
    {
        ++begin;
    }
    if (begin == rest.size())
    {
        rest = {};
        return false;
    }
    std::size_t end = begin;
    while (end < rest.size() && !isBlank(rest[end]))
    {
        ++end;
    }
    token = rest.substr(begin, end - begin);
    rest.remove_prefix(end);
    return true;
}

// A NUL byte is never valid OBJ or MTL text, so it is rejected before any parsing.
void rejectNulBytes(std::string_view text, const std::string & label)
{
    const std::size_t nul = text.find('\0');
    if (nul == std::string_view::npos)
    {
        return;
    }
    uint64_t line = 1;
    for (std::size_t i = 0; i < nul; ++i)
    {
        const bool lineEnd =
            text[i] == '\n' || (text[i] == '\r' && (i + 1 >= text.size() || text[i + 1] != '\n'));
        if (lineEnd)
        {
            ++line;
        }
    }
    fail(Where{&label, line}, "NUL byte in file");
}

struct Statement
{
    std::string_view text; // comment-free, continuation-joined and trimmed
    uint64_t line;         // first physical line of the statement
};

// Splits OBJ or MTL text into statements. Accepts LF, CRLF and CR line ends, skips
// a UTF-8 BOM, strips '#' comments, and joins lines that end in '\'.
class StatementReader
{
  public:
    StatementReader(std::string_view text, const std::string & label) : text_(text), label_(&label)
    {
        if (text_.size() >= 3 && static_cast<unsigned char>(text_[0]) == 0xEF
            && static_cast<unsigned char>(text_[1]) == 0xBB
            && static_cast<unsigned char>(text_[2]) == 0xBF)
        {
            pos_ = 3;
        }
    }

    bool next(Statement & out)
    {
        while (pos_ < text_.size())
        {
            uint64_t firstLine = 0;
            std::string_view content = stripComment(readPhysical(firstLine));
            if (!content.empty() && content.back() == '\\')
            {
                joined_.assign(content.substr(0, content.size() - 1));
                bool more = true;
                while (more && pos_ < text_.size())
                {
                    uint64_t ignoredLine = 0;
                    content = stripComment(readPhysical(ignoredLine));
                    more = !content.empty() && content.back() == '\\';
                    if (more)
                    {
                        content.remove_suffix(1);
                    }
                    // A space keeps the two halves of a split token apart.
                    joined_.push_back(' ');
                    joined_.append(content);
                    if (joined_.size() > kMaxLineBytes)
                    {
                        fail(Where{label_, firstLine}, "line longer than 1 MiB");
                    }
                }
                content = trimmed(joined_);
            }
            if (!content.empty())
            {
                out.text = content;
                out.line = firstLine;
                return true;
            }
        }
        return false;
    }

  private:
    // Reads the physical line at pos_, without its terminator, and moves past the
    // terminator. The scan stops one byte past the cap, so a hostile file without
    // newlines is rejected after at most 1 MiB of work.
    std::string_view readPhysical(uint64_t & lineNumber)
    {
        lineNumber = line_++;
        const std::size_t start = pos_;
        const std::size_t limit = std::min(text_.size(), static_cast<std::size_t>(start + kMaxLineBytes + 1));
        std::size_t end = start;
        while (end < limit && text_[end] != '\n' && text_[end] != '\r')
        {
            ++end;
        }
        if (end - start > kMaxLineBytes)
        {
            fail(Where{label_, lineNumber}, "line longer than 1 MiB");
        }
        if (end == text_.size())
        {
            pos_ = end;
        }
        else if (text_[end] == '\r' && end + 1 < text_.size() && text_[end + 1] == '\n')
        {
            pos_ = end + 2;
        }
        else
        {
            pos_ = end + 1;
        }
        return text_.substr(start, end - start);
    }

    static std::string_view stripComment(std::string_view line)
    {
        const std::size_t hash = line.find('#');
        if (hash != std::string_view::npos)
        {
            line = line.substr(0, hash);
        }
        return trimmed(line);
    }

    std::string_view text_;
    const std::string * label_;
    std::size_t pos_ = 0;
    uint64_t line_ = 1;
    std::string joined_;
};

// ---------------------------------------------------------------------------
// Numbers and indices (locale-independent via std::from_chars)
// ---------------------------------------------------------------------------

// The token as it appears in an error message. Built only on the error path, because
// the success path parses every number of a large file.
std::string quoted(std::string_view token)
{
    return "'" + std::string(token) + "'";
}

// Parses a decimal float the way std::from_chars does, for a body with no sign.
// Apple's libc++ has no from_chars overload for float, so there strtof_l runs in
// the C locale. The callers reject hex, nan, inf and commas before this point.
std::from_chars_result parseFloatChars(std::string_view body, float & value)
{
#if defined(__APPLE__)
    static const locale_t cLocale = newlocale(LC_ALL_MASK, "C", static_cast<locale_t>(nullptr));
    std::from_chars_result out{body.data(), std::errc{}};
    if (std::isspace(static_cast<unsigned char>(body.front())) != 0)
    {
        out.ec = std::errc::invalid_argument;
        return out;
    }
    const std::string buffer(body);
    char * end = nullptr;
    errno = 0;
    value = strtof_l(buffer.c_str(), &end, cLocale);
    if (end == buffer.c_str())
    {
        out.ec = std::errc::invalid_argument;
    }
    else
    {
        out.ptr = body.data() + (end - buffer.c_str());
        if (errno == ERANGE)
        {
            out.ec = std::errc::result_out_of_range;
        }
    }
    return out;
#else
    return std::from_chars(body.data(), body.data() + body.size(), value);
#endif
}

float parseFloat(std::string_view token, Where where)
{
    std::string_view body = token;
    if (!body.empty() && body.front() == '+')
    {
        body.remove_prefix(1); // from_chars rejects a leading '+'
    }
    if (body.empty())
    {
        fail(where, quoted(token) + " is not a number");
    }
    if (body.find(',') != std::string_view::npos)
    {
        fail(where, quoted(token) + " uses a comma decimal separator (use '.')");
    }
    if (body.find_first_of("xX") != std::string_view::npos)
    {
        fail(where, quoted(token) + " is a hexadecimal float, which is not allowed");
    }
    if (body.find_first_of("dD") != std::string_view::npos)
    {
        fail(where, quoted(token) + " uses a Fortran 'D' exponent, which is not allowed");
    }
    const std::size_t signLength = body.front() == '-' ? 1 : 0;
    if (signLength < body.size() && std::isalpha(static_cast<unsigned char>(body[signLength])) != 0)
    {
        fail(where, quoted(token) + " is not a number (nan and inf are not allowed)");
    }
    float value = 0.0f;
    const char * last = body.data() + body.size();
    const std::from_chars_result result = parseFloatChars(body, value);
    if (result.ec == std::errc::result_out_of_range)
    {
        fail(where, quoted(token) + " is out of range for a 32-bit float");
    }
    if (result.ec != std::errc{})
    {
        fail(where, quoted(token) + " is not a number");
    }
    if (result.ptr != last)
    {
        fail(where, quoted(token) + " has trailing characters");
    }
    return value;
}

int64_t parseInteger(std::string_view token, Where where)
{
    std::string_view body = token;
    if (!body.empty() && body.front() == '+')
    {
        body.remove_prefix(1);
    }
    if (body.empty())
    {
        fail(where, quoted(token) + " is not an integer");
    }
    int64_t value = 0;
    const char * last = body.data() + body.size();
    const std::from_chars_result result = std::from_chars(body.data(), last, value);
    if (result.ec == std::errc::result_out_of_range)
    {
        fail(where, quoted(token) + " is out of range");
    }
    if (result.ec != std::errc{} || result.ptr != last)
    {
        fail(where, quoted(token) + " is not an integer");
    }
    return value;
}

// Converts a 1-based OBJ index (or a negative index relative to the count defined so
// far at this line) to a 0-based array index.
uint32_t resolveIndex(int64_t raw, uint64_t current, uint64_t total, const char * kind, Where where)
{
    if (raw == 0)
    {
        fail(where, std::string(kind) + " index 0 is invalid (OBJ indices start at 1)");
    }
    if (raw >= kIndexMagnitudeLimit || raw <= -kIndexMagnitudeLimit)
    {
        fail(where, std::string(kind) + " index magnitude is 2^31 or more");
    }
    if (raw > 0)
    {
        if (static_cast<uint64_t>(raw) > total)
        {
            fail(where,
                 std::string(kind) + " index " + std::to_string(raw) + " is out of range ("
                     + std::to_string(total) + " defined in the file)");
        }
        return static_cast<uint32_t>(raw - 1);
    }
    const uint64_t back = static_cast<uint64_t>(-raw);
    if (back > current)
    {
        fail(where,
             std::string(kind) + " index " + std::to_string(raw)
                 + " reaches before the first definition");
    }
    return static_cast<uint32_t>(current - back);
}

// ---------------------------------------------------------------------------
// Builder records
// ---------------------------------------------------------------------------

struct ObjCorner // 12 B
{
    uint32_t position;
    uint32_t texcoord;
    uint32_t normal;
};
static_assert(sizeof(ObjCorner) == 12, "ObjCorner must be 12 B");

enum class CornerForm : uint8_t
{
    Vertex = 0,     // v
    VertexTexcoord, // v/vt
    VertexNormal,   // v//vn
    Full,           // v/vt/vn
};

struct FaceRecord // 16 B
{
    uint32_t firstCorner;
    uint32_t cornerCount;
    uint32_t segment;
    uint32_t smoothing;
};
static_assert(sizeof(FaceRecord) == 16, "FaceRecord must be 16 B");

// A run of faces under one mesh and one material. A new segment starts at o, g and
// usemtl. Faces of one segment become one primitive.
struct Segment // 8 B
{
    uint32_t mesh;
    uint32_t material; // index into the usemtl name table, kNone if none
};
static_assert(sizeof(Segment) == 8, "Segment must be 8 B");

struct ObjTriangle // 44 B
{
    ObjCorner corner[3];
    uint32_t segment;
    uint32_t smoothing;
};
static_assert(sizeof(ObjTriangle) == 44, "ObjTriangle must be 44 B");

struct VertexKey // 16 B
{
    uint32_t position;
    uint32_t texcoord;
    uint32_t normal;
    uint32_t smoothing;
    bool operator==(const VertexKey &) const = default;
};
static_assert(sizeof(VertexKey) == 16, "VertexKey must be 16 B");

struct VertexKeyHash
{
    std::size_t operator()(const VertexKey & key) const noexcept
    {
        uint64_t h = static_cast<uint64_t>(key.position) * 0x9E3779B185EBCA87ull;
        h ^= static_cast<uint64_t>(key.texcoord) * 0xC2B2AE3D27D4EB4Full;
        h ^= static_cast<uint64_t>(key.normal) * 0x165667B19E3779F9ull;
        h ^= static_cast<uint64_t>(key.smoothing) * 0x27D4EB2F165667C5ull;
        h ^= h >> 29;
        return static_cast<std::size_t>(h);
    }
};

uint64_t smoothKey(uint32_t position, uint32_t smoothing)
{
    return (static_cast<uint64_t>(position) << 32) | smoothing;
}

struct SmoothSum
{
    glm::dvec3 sum{0.0};
    glm::dvec3 first{0.0}; // used if the sum cancels to zero
};

struct Counts
{
    uint64_t positions = 0;
    uint64_t texcoords = 0;
    uint64_t normals = 0;
    uint64_t faces = 0;
    uint64_t corners = 0;
    uint64_t triangles = 0;
};

struct TextureOption
{
    const char * name;
    int arguments;
};

// Texture options with their argument counts. The file name is the rest of the line.
constexpr TextureOption kTextureOptions[] = {
    {"-blendu", 1},
    {"-blendv", 1},
    {"-bm", 1},
    {"-boost", 1},
    {"-clamp", 1},
    {"-imfchan", 1},
    {"-mm", 2},
    {"-o", 3},
    {"-s", 3},
    {"-t", 3},
    {"-texres", 1},
    {"-type", 1},
};

int textureOptionArguments(std::string_view token)
{
    for (const TextureOption & option : kTextureOptions)
    {
        if (token == option.name)
        {
            return option.arguments;
        }
    }
    return -1;
}

bool isIgnoredObjKeyword(std::string_view keyword)
{
    static constexpr std::string_view kIgnored[] = {
        "l",
        "p",
        "vp",
        "cstype",
        "curv",
        "curv2",
        "surf",
        "parm",
        "trim",
        "hole",
        "end",
        "mg",
        "bevel",
        "lod",
        "shadow_obj",
        "trace_obj",
    };
    return std::find(std::begin(kIgnored), std::end(kIgnored), keyword) != std::end(kIgnored);
}

// Mutable state of one material block in an MTL file, until newmtl or end of file.
struct PendingMaterial
{
    std::string name;
    glm::vec3 diffuse{0.0f};
    bool hasDiffuse = false;
    glm::vec3 emissive{0.0f};
    float dissolve = 1.0f;
    float metallic = 0.0f;
    float roughness = 1.0f;
    bool hasRoughness = false;
    float shininess = 0.0f;
    bool hasShininess = false;
    std::string mapKd;
    std::string mapD;
};

// Triangle geometry helpers.

// Signed doubled area of (a, b, c) in the plane.
double orient(const glm::dvec2 & a, const glm::dvec2 & b, const glm::dvec2 & c)
{
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
}

bool insideClosedTriangle(const glm::dvec2 & p, const glm::dvec2 & a, const glm::dvec2 & b,
                          const glm::dvec2 & c, double sign)
{
    return orient(a, b, p) * sign >= 0.0 && orient(b, c, p) * sign >= 0.0
           && orient(c, a, p) * sign >= 0.0;
}

// True for a proper crossing of segments ab and cd (touching is not counted).
bool properlyCross(const glm::dvec2 & a, const glm::dvec2 & b, const glm::dvec2 & c,
                   const glm::dvec2 & d)
{
    const double o1 = orient(a, b, c);
    const double o2 = orient(a, b, d);
    const double o3 = orient(c, d, a);
    const double o4 = orient(c, d, b);
    return ((o1 > 0.0 && o2 < 0.0) || (o1 < 0.0 && o2 > 0.0))
           && ((o3 > 0.0 && o4 < 0.0) || (o3 < 0.0 && o4 > 0.0));
}

// Triangulates a planar polygon given in order. Returns false when the polygon
// self-intersects, when clipping stalls, or when the budget runs out. The caller
// then fans it. Output: triples of local indices into p.
bool triangulatePolygon(const std::vector<glm::dvec3> & p, std::vector<uint32_t> & out)
{
    out.clear();
    const std::size_t n = p.size();

    // Newell's normal. Its dominant axis picks the projection plane.
    glm::dvec3 normal(0.0);
    for (std::size_t i = 0; i < n; ++i)
    {
        const glm::dvec3 & a = p[i];
        const glm::dvec3 & b = p[(i + 1) % n];
        normal.x += (a.y - b.y) * (a.z + b.z);
        normal.y += (a.z - b.z) * (a.x + b.x);
        normal.z += (a.x - b.x) * (a.y + b.y);
    }
    if (normal.x == 0.0 && normal.y == 0.0 && normal.z == 0.0)
    {
        return false;
    }
    const glm::dvec3 magnitude = glm::abs(normal);
    int axis = 2;
    if (magnitude.x >= magnitude.y && magnitude.x >= magnitude.z)
    {
        axis = 0;
    }
    else if (magnitude.y >= magnitude.z)
    {
        axis = 1;
    }
    // Dropping the dominant axis keeps the projected signed area equal to the
    // Newell component along that axis, so its sign gives the orientation.
    std::vector<glm::dvec2> q(n);
    for (std::size_t i = 0; i < n; ++i)
    {
        if (axis == 0)
        {
            q[i] = glm::dvec2(p[i].y, p[i].z);
        }
        else if (axis == 1)
        {
            q[i] = glm::dvec2(p[i].z, p[i].x);
        }
        else
        {
            q[i] = glm::dvec2(p[i].x, p[i].y);
        }
    }
    const double sign = normal[axis] > 0.0 ? 1.0 : -1.0;

    for (std::size_t i = 0; i < n; ++i)
    {
        const std::size_t iNext = (i + 1) % n;
        for (std::size_t j = i + 2; j < n; ++j)
        {
            const std::size_t jNext = (j + 1) % n;
            if (jNext == i)
            {
                continue; // the two edges share a vertex
            }
            if (properlyCross(q[i], q[iNext], q[j], q[jNext]))
            {
                return false;
            }
        }
    }

    std::vector<uint32_t> ring(n);
    std::iota(ring.begin(), ring.end(), 0u);
    uint64_t budget = kEarClipBudget;
    while (ring.size() > 3)
    {
        const std::size_t m = ring.size();
        bool clipped = false;
        for (std::size_t k = 0; k < m && !clipped; ++k)
        {
            const uint32_t a = ring[(k + m - 1) % m];
            const uint32_t b = ring[k];
            const uint32_t c = ring[(k + 1) % m];
            const double turn = orient(q[a], q[b], q[c]) * sign;
            if (turn < 0.0)
            {
                continue; // reflex
            }
            if (turn == 0.0)
            {
                // A collinear vertex adds no area. Dropping it keeps the ring intact.
                ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(k));
                clipped = true;
                break;
            }
            bool blocked = false;
            for (std::size_t t = 0; t < m && !blocked; ++t)
            {
                const uint32_t w = ring[t];
                if (w == a || w == b || w == c)
                {
                    continue;
                }
                if (budget == 0)
                {
                    return false;
                }
                --budget;
                blocked = insideClosedTriangle(q[w], q[a], q[b], q[c], sign);
            }
            if (!blocked)
            {
                out.push_back(a);
                out.push_back(b);
                out.push_back(c);
                ring.erase(ring.begin() + static_cast<std::ptrdiff_t>(k));
                clipped = true;
            }
        }
        if (!clipped)
        {
            return false;
        }
    }
    out.push_back(ring[0]);
    out.push_back(ring[1]);
    out.push_back(ring[2]);
    return true;
}

glm::vec3 unitOrFallback(const glm::dvec3 & v, const glm::dvec3 & fallback)
{
    double length = glm::length(v);
    glm::dvec3 unit = v;
    if (length == 0.0)
    {
        unit = fallback;
        length = glm::length(fallback);
    }
    return glm::vec3(static_cast<float>(unit.x / length),
                     static_cast<float>(unit.y / length),
                     static_cast<float>(unit.z / length));
}

bool isZeroNormal(const glm::vec3 & n)
{
    return n.x == 0.0f && n.y == 0.0f && n.z == 0.0f;
}

// Luma with the Rec. 601 weights in 8-bit fixed point (sums to 256).
uint32_t luma8(const uint8_t * rgba)
{
    return (77u * rgba[0] + 150u * rgba[1] + 29u * rgba[2] + 128u) >> 8;
}

// ---------------------------------------------------------------------------
// The shared parser. Pass 1 counts and checks limits, pass 2 parses into raw arrays,
// and pass 3 builds triangles, vertices, primitives and meshes. Pass 3 runs after
// every index is known, because a positive index may refer forward.
// ---------------------------------------------------------------------------

class ObjBuilder
{
  public:
    ObjBuilder(const std::string & label, ObjFileLoader loader, const MeshReadOptions & options)
        : label_(label), loader_(std::move(loader)), opts_(options)
    {
    }

    std::shared_ptr<MeshScene> build(std::string_view text)
    {
        rejectNulBytes(text, label_);
        countStatements(text);
        reserveForCounts();
        meshNames_.emplace_back();
        segments_.push_back(Segment{0, kNone});
        StatementReader reader(text, label_);
        Statement statement;
        while (reader.next(statement))
        {
            parseStatement(statement);
        }
        auto scene = std::make_shared<MeshScene>();
        buildGeometry(*scene);
        scene->warnings = std::move(warnings_);
        return scene;
    }

  private:
    Where at(uint64_t line) const
    {
        return Where{&label_, line};
    }

    uint64_t vertexLimit() const
    {
        return std::min<uint64_t>(opts_.maxVertices, kMaxAddressableVertices);
    }

    void addWarning(Where where, const std::string & what)
    {
        warnings_.push_back(describe(where, what));
    }

    void warnOnce(const std::string & key, const std::string & what, Where where)
    {
        if (warnedKeys_.insert(key).second)
        {
            addWarning(where, what);
        }
    }

    // Pass 1: statement counts and limit checks, before any large allocation.
    void countStatements(std::string_view text)
    {
        StatementReader reader(text, label_);
        Statement statement;
        while (reader.next(statement))
        {
            const Where where = at(statement.line);
            std::string_view rest = statement.text;
            std::string_view keyword;
            nextToken(rest, keyword);
            if (keyword == "v")
            {
                if (++counts_.positions > vertexLimit())
                {
                    fail(where, "vertex count exceeds maxVertices");
                }
            }
            else if (keyword == "vt")
            {
                if (++counts_.texcoords > vertexLimit())
                {
                    fail(where, "texture coordinate count exceeds maxVertices");
                }
            }
            else if (keyword == "vn")
            {
                if (++counts_.normals > vertexLimit())
                {
                    fail(where, "normal count exceeds maxVertices");
                }
            }
            else if (keyword == "f")
            {
                countFace(rest, where);
            }
        }
    }

    void countFace(std::string_view rest, Where where)
    {
        uint64_t n = 0;
        std::string_view token;
        while (nextToken(rest, token))
        {
            ++n;
        }
        if (n < 3)
        {
            return; // skipped in pass 2
        }
        if (n > opts_.maxPolygonVertices)
        {
            fail(where, "face with " + std::to_string(n) + " vertices exceeds maxPolygonVertices");
        }
        counts_.faces += 1;
        counts_.corners += n;
        counts_.triangles += n - 2;
        if (counts_.triangles > opts_.maxTriangles)
        {
            fail(where, "triangle count exceeds maxTriangles");
        }
        if (counts_.triangles > kMaxAddressableIndices / 3)
        {
            fail(where, "triangle count exceeds the 32-bit index range");
        }
        if (counts_.corners > kMaxAddressableCorners)
        {
            fail(where, "face corner count exceeds the 32-bit index range");
        }
    }

    void reserveForCounts()
    {
        positions_.reserve(counts_.positions);
        texcoords_.reserve(counts_.texcoords);
        normals_.reserve(counts_.normals);
        faceRecords_.reserve(counts_.faces);
        corners_.reserve(counts_.corners);
    }

    // Pass 2: keyword dispatch.
    void parseStatement(const Statement & statement)
    {
        const Where where = at(statement.line);
        std::string_view rest = statement.text;
        std::string_view keyword;
        nextToken(rest, keyword);
        if (keyword == "v")
        {
            parsePosition(rest, where);
        }
        else if (keyword == "vt")
        {
            parseTexcoord(rest, where);
        }
        else if (keyword == "vn")
        {
            parseNormal(rest, where);
        }
        else if (keyword == "f")
        {
            parseFace(rest, where);
        }
        else if (keyword == "s")
        {
            parseSmoothing(rest, where);
        }
        else if (keyword == "o")
        {
            startMesh(trimmed(rest));
        }
        else if (keyword == "g")
        {
            startSegment();
        }
        else if (keyword == "usemtl")
        {
            parseUseMaterial(trimmed(rest), where);
        }
        else if (keyword == "mtllib")
        {
            parseMtllib(trimmed(rest), where);
        }
        else if (isIgnoredObjKeyword(keyword))
        {
            const std::string name(keyword);
            warnOnce("statement:" + name,
                     "statement '" + name + "' is not supported and is ignored",
                     where);
        }
        else
        {
            const std::string name(keyword);
            warnOnce("statement:" + name, "unknown statement '" + name + "' is ignored", where);
        }
    }

    void parsePosition(std::string_view rest, Where where)
    {
        float values[6] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        std::size_t count = 0;
        std::string_view token;
        while (nextToken(rest, token))
        {
            if (count == 6)
            {
                fail(where, "v has more than 6 numbers");
            }
            values[count++] = parseFloat(token, where);
        }
        if (count != 3 && count != 4 && count != 6)
        {
            fail(where, "v needs 3, 4 or 6 numbers");
        }
        if (count == 4 && values[3] != 1.0f)
        {
            warnOnce("v:w", "w values other than 1 are ignored", where);
        }
        if (count == 6)
        {
            warnOnce("v:color", "vertex colors (v x y z r g b) are ignored", where);
        }
        positions_.emplace_back(values[0], values[1], values[2]);
    }

    void parseTexcoord(std::string_view rest, Where where)
    {
        float values[3] = {0.0f, 0.0f, 0.0f};
        std::size_t count = 0;
        std::string_view token;
        while (nextToken(rest, token))
        {
            if (count == 3)
            {
                fail(where, "vt has more than 3 numbers");
            }
            values[count++] = parseFloat(token, where);
        }
        if (count == 0)
        {
            fail(where, "vt needs 1 to 3 numbers");
        }
        // The w component of a 3D texture coordinate is not used.
        texcoords_.emplace_back(values[0], count > 1 ? values[1] : 0.0f);
    }

    void parseNormal(std::string_view rest, Where where)
    {
        float values[3] = {0.0f, 0.0f, 0.0f};
        std::size_t count = 0;
        std::string_view token;
        while (nextToken(rest, token))
        {
            if (count == 3)
            {
                fail(where, "vn has more than 3 numbers");
            }
            values[count++] = parseFloat(token, where);
        }
        if (count != 3)
        {
            fail(where, "vn needs 3 numbers");
        }
        // Normalized in double so large components cannot overflow. A zero vector
        // stays zero and marks the normal as unusable.
        const double x = values[0];
        const double y = values[1];
        const double z = values[2];
        const double length = std::sqrt(x * x + y * y + z * z);
        if (length == 0.0)
        {
            normals_.emplace_back(0.0f, 0.0f, 0.0f);
        }
        else
        {
            normals_.emplace_back(static_cast<float>(x / length),
                                  static_cast<float>(y / length),
                                  static_cast<float>(z / length));
        }
    }

    // Parses one face corner token: v, v/vt, v//vn or v/vt/vn.
    CornerForm parseCorner(std::string_view token, Where where, ObjCorner & out) const
    {
        const std::size_t first = token.find('/');
        const std::string_view vertexText = token.substr(0, first);
        if (vertexText.empty())
        {
            fail(where, "empty vertex index in '" + std::string(token) + "'");
        }
        out.position = resolveIndex(
            parseInteger(vertexText, where), positions_.size(), counts_.positions, "vertex", where);
        out.texcoord = kNone;
        out.normal = kNone;
        if (first == std::string_view::npos)
        {
            return CornerForm::Vertex;
        }
        const std::size_t second = token.find('/', first + 1);
        if (second == std::string_view::npos)
        {
            const std::string_view texText = token.substr(first + 1);
            if (texText.empty())
            {
                fail(where, "empty texture index in '" + std::string(token) + "'");
            }
            out.texcoord = resolveIndex(parseInteger(texText, where),
                                        texcoords_.size(),
                                        counts_.texcoords,
                                        "texture",
                                        where);
            return CornerForm::VertexTexcoord;
        }
        if (token.find('/', second + 1) != std::string_view::npos)
        {
            fail(where, "too many '/' in '" + std::string(token) + "'");
        }
        const std::string_view texText = token.substr(first + 1, second - first - 1);
        const std::string_view normalText = token.substr(second + 1);
        if (normalText.empty())
        {
            fail(where, "empty normal index in '" + std::string(token) + "'");
        }
        out.normal = resolveIndex(
            parseInteger(normalText, where), normals_.size(), counts_.normals, "normal", where);
        if (texText.empty())
        {
            return CornerForm::VertexNormal;
        }
        out.texcoord = resolveIndex(
            parseInteger(texText, where), texcoords_.size(), counts_.texcoords, "texture", where);
        return CornerForm::Full;
    }

    void parseFace(std::string_view rest, Where where)
    {
        faceCorners_.clear();
        CornerForm form = CornerForm::Vertex;
        std::string_view token;
        while (nextToken(rest, token))
        {
            ObjCorner corner{};
            const CornerForm cornerForm = parseCorner(token, where, corner);
            if (faceCorners_.empty())
            {
                form = cornerForm;
            }
            else if (cornerForm != form)
            {
                fail(where, "mixed vertex forms within one face");
            }
            faceCorners_.push_back(corner);
        }
        if (faceCorners_.size() < 3)
        {
            ++skippedFaces_;
            return;
        }
        FaceRecord record{};
        record.firstCorner = static_cast<uint32_t>(corners_.size());
        record.cornerCount = static_cast<uint32_t>(faceCorners_.size());
        record.segment = static_cast<uint32_t>(segments_.size() - 1);
        record.smoothing = smoothing_;
        faceRecords_.push_back(record);
        corners_.insert(corners_.end(), faceCorners_.begin(), faceCorners_.end());
    }

    void parseSmoothing(std::string_view rest, Where where)
    {
        std::string_view token;
        if (!nextToken(rest, token))
        {
            fail(where, "s needs a smoothing group");
        }
        if (token == "off")
        {
            smoothing_ = 0;
        }
        else if (token == "on")
        {
            smoothing_ = 1;
        }
        else
        {
            const int64_t group = parseInteger(token, where);
            if (group < 0 || group > 0xFFFFFFFFll)
            {
                fail(where, "smoothing group is out of range");
            }
            smoothing_ = static_cast<uint32_t>(group);
        }
    }

    void startMesh(std::string_view name)
    {
        meshNames_.emplace_back(name);
        segments_.push_back(
            Segment{static_cast<uint32_t>(meshNames_.size() - 1), currentMaterialName_});
    }

    void startSegment()
    {
        segments_.push_back(
            Segment{static_cast<uint32_t>(meshNames_.size() - 1), currentMaterialName_});
    }

    void parseUseMaterial(std::string_view name, Where where)
    {
        if (name.empty())
        {
            fail(where, "usemtl needs a material name");
        }
        const std::string key(name);
        const auto inserted =
            usemtlIds_.try_emplace(key, static_cast<uint32_t>(usemtlNames_.size()));
        if (inserted.second)
        {
            usemtlNames_.push_back(key);
        }
        currentMaterialName_ = inserted.first->second;
        startSegment();
    }

    void parseMtllib(std::string_view name, Where where)
    {
        if (name.empty())
        {
            addWarning(where, "mtllib needs a file name");
            return;
        }
        loadMaterialLibrary(std::string(name), where);
    }

    // mtllib takes the rest of the line. When no file has that exact name, the line
    // is split on blanks, as older exporters wrote several names on one line.
    void loadMaterialLibrary(const std::string & name, Where where)
    {
        if (tryLoadMtl(name))
        {
            return;
        }
        if (name.find_first_of(" \t") != std::string::npos)
        {
            std::string_view rest = name;
            std::string_view token;
            while (nextToken(rest, token))
            {
                const std::string single(token);
                if (!tryLoadMtl(single))
                {
                    addWarning(where, "mtllib '" + single + "' is missing or rejected");
                }
            }
            return;
        }
        addWarning(where, "mtllib '" + name + "' is missing or rejected; default materials apply");
    }

    // Returns true when the name was handled (loaded now or earlier, or skipped for
    // size). Returns false when the loader did not supply it.
    bool tryLoadMtl(const std::string & name)
    {
        if (loadedMtls_.count(name) != 0)
        {
            return true;
        }
        if (!loader_)
        {
            return false;
        }
        std::vector<uint8_t> bytes;
        if (!loader_(name, bytes))
        {
            return false;
        }
        loadedMtls_.insert(name);
        if (bytes.size() > kMaxMtlBytes)
        {
            addWarning(at(0), "MTL file '" + name + "' exceeds 64 MiB and is skipped");
            return true;
        }
        const std::string_view text(reinterpret_cast<const char *>(bytes.data()), bytes.size());
        parseMtlText(text, name);
        return true;
    }

    // ---------------------------------------------------------------------
    // MTL
    // ---------------------------------------------------------------------

    void parseMtlText(std::string_view text, const std::string & fileName)
    {
        rejectNulBytes(text, fileName);
        StatementReader reader(text, fileName);
        PendingMaterial pending;
        bool active = false;
        std::set<std::string> ignored;
        Statement statement;
        while (reader.next(statement))
        {
            const Where where{&fileName, statement.line};
            std::string_view rest = statement.text;
            std::string_view keyword;
            nextToken(rest, keyword);
            if (keyword == "newmtl")
            {
                if (active)
                {
                    finishMaterial(pending, where);
                }
                const std::string_view name = trimmed(rest);
                if (name.empty())
                {
                    fail(where, "newmtl needs a name");
                }
                pending = PendingMaterial{};
                pending.name = std::string(name);
                active = true;
                continue;
            }
            if (!active)
            {
                warnOnce("mtl-before-newmtl:" + fileName,
                         "MTL statements before the first newmtl are ignored",
                         where);
                continue;
            }
            if (keyword == "Kd")
            {
                pending.hasDiffuse = parseColor(rest, pending.diffuse, where);
            }
            else if (keyword == "Ke")
            {
                parseColor(rest, pending.emissive, where);
            }
            else if (keyword == "d")
            {
                pending.dissolve = std::clamp(lastFloat(rest, where), 0.0f, 1.0f);
            }
            else if (keyword == "Tr")
            {
                pending.dissolve = std::clamp(1.0f - lastFloat(rest, where), 0.0f, 1.0f);
            }
            else if (keyword == "map_Kd")
            {
                pending.mapKd = textureName(rest, where);
                if (pending.mapKd.empty())
                {
                    addWarning(where, "map_Kd has no file name");
                }
            }
            else if (keyword == "map_d")
            {
                pending.mapD = textureName(rest, where);
                if (pending.mapD.empty())
                {
                    addWarning(where, "map_d has no file name");
                }
            }
            else if (keyword == "Pm")
            {
                pending.metallic = std::clamp(lastFloat(rest, where), 0.0f, 1.0f);
            }
            else if (keyword == "Pr")
            {
                pending.roughness = std::clamp(lastFloat(rest, where), 0.0f, 1.0f);
                pending.hasRoughness = true;
            }
            else if (keyword == "Ns")
            {
                pending.shininess = std::clamp(lastFloat(rest, where), 0.0f, 1000.0f);
                pending.hasShininess = true;
            }
            else
            {
                // Ka, Ks, illum, map_Ks and the rest are reported once per file.
                ignored.insert(std::string(keyword));
            }
        }
        if (active)
        {
            finishMaterial(pending, Where{&fileName, 0});
        }
        if (!ignored.empty())
        {
            std::string list;
            for (const std::string & key : ignored)
            {
                list += (list.empty() ? "" : ", ") + key;
            }
            addWarning(Where{&fileName, 0}, "MTL keys not supported in 1.2 are ignored: " + list);
        }
    }

    // Returns false when the color is in a form this reader does not support
    // (spectral or xyz), which is then ignored with a warning.
    bool parseColor(std::string_view rest, glm::vec3 & out, Where where)
    {
        std::string_view tokens[3];
        std::size_t count = 0;
        std::string_view token;
        while (nextToken(rest, token) && count < 3)
        {
            // Only a leading word means spectral or xyz; a bad number later is an error.
            if (count == 0 && std::isalpha(static_cast<unsigned char>(token.front())) != 0)
            {
                addWarning(where, "spectral or xyz colors are not supported and are ignored");
                return false;
            }
            tokens[count++] = token;
        }
        if (count < 3)
        {
            fail(where, "color needs three numbers");
        }
        out = glm::vec3(parseFloat(tokens[0], where),
                        parseFloat(tokens[1], where),
                        parseFloat(tokens[2], where));
        return true;
    }

    // The value is the last token, which also skips a leading "-halo" option.
    float lastFloat(std::string_view rest, Where where) const
    {
        std::string_view token;
        std::string_view last;
        bool any = false;
        while (nextToken(rest, token))
        {
            last = token;
            any = true;
        }
        if (!any)
        {
            fail(where, "missing value");
        }
        return parseFloat(last, where);
    }

    // Skips texture options with their known argument counts. The file name is the
    // rest of the line, so it may contain blanks.
    std::string textureName(std::string_view rest, Where where)
    {
        std::string_view cursor = rest;
        std::string_view token;
        for (;;)
        {
            std::string_view probe = cursor;
            if (!nextToken(probe, token))
            {
                return {};
            }
            if (token.front() != '-')
            {
                break;
            }
            int arguments = textureOptionArguments(token);
            if (arguments < 0)
            {
                warnOnce("texopt:" + std::string(token),
                         "texture option '" + std::string(token) + "' is not known and is ignored",
                         where);
                arguments = 0;
            }
            cursor = probe;
            for (int i = 0; i < arguments; ++i)
            {
                std::string_view skipped;
                if (!nextToken(cursor, skipped))
                {
                    return {};
                }
            }
        }
        return std::string(trimmed(cursor));
    }

    uint32_t pushMaterial(Material && material)
    {
        if (materials_.size() >= opts_.maxMaterials)
        {
            fail(at(0), "material count exceeds maxMaterials");
        }
        materials_.push_back(std::move(material));
        return static_cast<uint32_t>(materials_.size() - 1);
    }

    void finishMaterial(const PendingMaterial & pending, Where where)
    {
        const bool textured = !pending.mapKd.empty() || !pending.mapD.empty();
        Material material;
        material.name = pending.name;
        // Textured materials default to white so the texture shows unmodified.
        const glm::vec3 rgb =
            pending.hasDiffuse ? pending.diffuse : (textured ? glm::vec3(1.0f) : glm::vec3(0.8f));
        material.baseColorFactor = glm::vec4(rgb, pending.dissolve);
        material.emissiveFactor = pending.emissive;
        material.metallicFactor = pending.metallic;
        if (pending.hasRoughness)
        {
            material.roughnessFactor = pending.roughness;
        }
        else if (pending.hasShininess)
        {
            material.roughnessFactor = std::sqrt(2.0f / (pending.shininess + 2.0f));
        }
        else
        {
            material.roughnessFactor = 1.0f;
        }
        material.alphaCutoff = 0.5f;
        if (pending.dissolve < 1.0f)
        {
            material.alphaMode = AlphaMode::Blend;
        }
        else if (!pending.mapD.empty())
        {
            material.alphaMode = AlphaMode::Mask;
        }
        material.baseColorTexture.texture = resolveBaseTexture(pending.mapKd, pending.mapD, where);
        material.baseColorTexture.texCoord = 0;
        const uint32_t index = pushMaterial(std::move(material));
        materialByName_[pending.name] = index;
    }

    uint32_t defaultMaterial()
    {
        if (defaultMaterialIndex_ == kNone)
        {
            Material material;
            material.name = "default";
            material.baseColorFactor = glm::vec4(0.8f, 0.8f, 0.8f, 1.0f);
            material.metallicFactor = 0.0f;
            material.roughnessFactor = 1.0f;
            defaultMaterialIndex_ = pushMaterial(std::move(material));
        }
        return defaultMaterialIndex_;
    }

    // ---------------------------------------------------------------------
    // Textures
    // ---------------------------------------------------------------------

    // Builds the base color texture from map_Kd and map_d. When both exist, the map_d
    // luminance multiplies the A channel of map_Kd. Without map_Kd the texture is
    // white RGB with that alpha.
    int32_t resolveBaseTexture(const std::string & colorName, const std::string & alphaName,
                               Where where)
    {
        if (colorName.empty() && alphaName.empty())
        {
            return -1;
        }
        const std::string key = colorName + '\n' + alphaName;
        const auto cached = textureCache_.find(key);
        if (cached != textureCache_.end())
        {
            return cached->second;
        }
        DecodedImage color;
        DecodedImage alpha;
        const bool hasColor = !colorName.empty() && loadDecodedImage(colorName, color, where);
        const bool hasAlpha = !alphaName.empty() && loadDecodedImage(alphaName, alpha, where);
        int32_t index = -1;
        if (hasColor && hasAlpha)
        {
            index = addTexture(combineAlpha(color, alpha));
        }
        else if (hasColor)
        {
            index = addTexture(std::move(color));
        }
        else if (hasAlpha)
        {
            index = addTexture(alphaOnlyTexture(alpha));
        }
        textureCache_.emplace(key, index);
        return index;
    }

    bool loadDecodedImage(const std::string & name, DecodedImage & out, Where where)
    {
        std::vector<uint8_t> bytes;
        if (!loader_ || !loader_(name, bytes))
        {
            addWarning(
                where,
                "texture '" + name + "' is missing or rejected; the material uses its factor");
            return false;
        }
        std::string error;
        if (!decodeImageRGBA8(bytes.data(), bytes.size(), opts_, out, error))
        {
            addWarning(where,
                       "texture '" + name + "' failed to decode (" + error
                           + "); the material uses its factor");
            return false;
        }
        return true;
    }

    // Resamples the alpha image to the color image's size with nearest sampling.
    static DecodedImage combineAlpha(const DecodedImage & color, const DecodedImage & alpha)
    {
        DecodedImage out;
        out.width = color.width;
        out.height = color.height;
        out.rgba8.resize(static_cast<std::size_t>(color.width) * color.height * 4);
        for (uint32_t y = 0; y < color.height; ++y)
        {
            const uint64_t sy = static_cast<uint64_t>(y) * alpha.height / color.height;
            for (uint32_t x = 0; x < color.width; ++x)
            {
                const uint64_t sx = static_cast<uint64_t>(x) * alpha.width / color.width;
                const uint8_t * source =
                    &color.rgba8[(static_cast<std::size_t>(y) * color.width + x) * 4];
                const uint8_t * alphaPixel =
                    &alpha.rgba8[(static_cast<std::size_t>(sy) * alpha.width + sx) * 4];
                uint8_t * target = &out.rgba8[(static_cast<std::size_t>(y) * color.width + x) * 4];
                target[0] = source[0];
                target[1] = source[1];
                target[2] = source[2];
                target[3] = static_cast<uint8_t>(
                    (static_cast<uint32_t>(source[3]) * luma8(alphaPixel) + 127u) / 255u);
            }
        }
        return out;
    }

    static DecodedImage alphaOnlyTexture(const DecodedImage & alpha)
    {
        DecodedImage out;
        out.width = alpha.width;
        out.height = alpha.height;
        out.rgba8.resize(static_cast<std::size_t>(alpha.width) * alpha.height * 4);
        for (std::size_t i = 0; i < static_cast<std::size_t>(alpha.width) * alpha.height; ++i)
        {
            uint8_t * target = &out.rgba8[i * 4];
            target[0] = 255;
            target[1] = 255;
            target[2] = 255;
            target[3] = static_cast<uint8_t>(luma8(&alpha.rgba8[i * 4]));
        }
        return out;
    }

    int32_t addTexture(DecodedImage && image)
    {
        if (textures_.size() >= opts_.maxTextures)
        {
            fail(at(0), "texture count exceeds maxTextures");
        }
        if (image.rgba8.size() > opts_.maxTotalTextureBytes - textureBytes_)
        {
            fail(at(0), "total texture bytes exceed maxTotalTextureBytes");
        }
        textureBytes_ += image.rgba8.size();
        MeshTexture texture;
        texture.width = image.width;
        texture.height = image.height;
        texture.rgba8 = std::move(image.rgba8);
        textures_.push_back(std::move(texture));
        return static_cast<int32_t>(textures_.size() - 1);
    }

    // ---------------------------------------------------------------------
    // Pass 3: geometry
    // ---------------------------------------------------------------------

    glm::dvec3 position(uint32_t index) const
    {
        return glm::dvec3(positions_[index]);
    }

    glm::dvec3 triangleCross(const ObjTriangle & tri) const
    {
        const glm::dvec3 a = position(tri.corner[0].position);
        const glm::dvec3 b = position(tri.corner[1].position);
        const glm::dvec3 c = position(tri.corner[2].position);
        return glm::cross(b - a, c - a);
    }

    // A corner with its own valid normal (vn), without a zero-length marker.
    bool usesFileNormal(const ObjCorner & corner) const
    {
        return corner.normal != kNone && !isZeroNormal(normals_[corner.normal]);
    }

    // A corner without a normal, in a smoothing group: area-weighted per position.
    static bool usesSmoothNormal(const ObjTriangle & tri, const ObjCorner & corner)
    {
        return corner.normal == kNone && tri.smoothing != 0;
    }

    void addTriangle(const ObjCorner & a, const ObjCorner & b, const ObjCorner & c,
                     const FaceRecord & face)
    {
        if (a.position == b.position || b.position == c.position || a.position == c.position)
        {
            ++degenerateTriangles_;
            return;
        }
        const glm::dvec3 pa = position(a.position);
        const glm::dvec3 cross = glm::cross(position(b.position) - pa, position(c.position) - pa);
        if (cross.x == 0.0 && cross.y == 0.0 && cross.z == 0.0)
        {
            ++degenerateTriangles_;
            return;
        }
        ObjTriangle tri{};
        tri.corner[0] = a;
        tri.corner[1] = b;
        tri.corner[2] = c;
        tri.segment = face.segment;
        tri.smoothing = face.smoothing;
        triangles_.push_back(tri);
    }

    void emitFace(const FaceRecord & face)
    {
        const ObjCorner * c = &corners_[face.firstCorner];
        if (face.cornerCount == 3)
        {
            addTriangle(c[0], c[1], c[2], face);
            return;
        }
        if (face.cornerCount == 4)
        {
            // Split along the shorter diagonal. A tie keeps 0-2.
            const glm::dvec3 p0 = position(c[0].position);
            const glm::dvec3 p1 = position(c[1].position);
            const glm::dvec3 p2 = position(c[2].position);
            const glm::dvec3 p3 = position(c[3].position);
            const double diagonal02 = glm::dot(p2 - p0, p2 - p0);
            const double diagonal13 = glm::dot(p3 - p1, p3 - p1);
            if (diagonal13 < diagonal02)
            {
                addTriangle(c[0], c[1], c[3], face);
                addTriangle(c[1], c[2], c[3], face);
            }
            else
            {
                addTriangle(c[0], c[1], c[2], face);
                addTriangle(c[0], c[2], c[3], face);
            }
            return;
        }
        polygon_.clear();
        for (uint32_t i = 0; i < face.cornerCount; ++i)
        {
            polygon_.push_back(position(c[i].position));
        }
        if (!triangulatePolygon(polygon_, localTriangles_))
        {
            ++fallbackPolygons_;
            localTriangles_.clear();
            for (uint32_t i = 1; i + 1 < face.cornerCount; ++i)
            {
                localTriangles_.push_back(0);
                localTriangles_.push_back(i);
                localTriangles_.push_back(i + 1);
            }
        }
        for (std::size_t t = 0; t < localTriangles_.size(); t += 3)
        {
            addTriangle(
                c[localTriangles_[t]], c[localTriangles_[t + 1]], c[localTriangles_[t + 2]], face);
        }
    }

    uint32_t resolveMaterial(uint32_t nameId)
    {
        if (nameId == kNone)
        {
            warnOnce(
                "no-usemtl",
                "faces without usemtl use the default material (base 0.8, metallic 0, roughness 1)",
                at(0));
            return defaultMaterial();
        }
        const std::string & name = usemtlNames_[nameId];
        const auto found = materialByName_.find(name);
        if (found != materialByName_.end())
        {
            return found->second;
        }
        warnOnce("usemtl:" + name,
                 "material '" + name
                     + "' is not defined by any loaded MTL file; the default material is used",
                 at(0));
        return defaultMaterial();
    }

    void buildGeometry(MeshScene & scene)
    {
        if (positions_.size() != counts_.positions || texcoords_.size() != counts_.texcoords
            || normals_.size() != counts_.normals)
        {
            throw std::logic_error("ObjReader: internal error: pass 1 and pass 2 counts differ");
        }

        triangles_.reserve(counts_.triangles);
        for (const FaceRecord & face : faceRecords_)
        {
            emitFace(face);
        }

        // Area-weighted normals per (position, smoothing group). The raw cross
        // product has length 2 * area, so summing it weights by area.
        std::unordered_map<uint64_t, SmoothSum> smooth;
        for (const ObjTriangle & tri : triangles_)
        {
            if (tri.smoothing == 0)
            {
                continue;
            }
            const glm::dvec3 cross = triangleCross(tri);
            for (const ObjCorner & corner : tri.corner)
            {
                if (!usesSmoothNormal(tri, corner))
                {
                    continue;
                }
                const auto inserted = smooth.try_emplace(smoothKey(corner.position, tri.smoothing));
                if (inserted.second)
                {
                    inserted.first->second.first = cross;
                }
                inserted.first->second.sum += cross;
            }
        }

        const uint64_t limit = vertexLimit();
        const uint64_t cornerBound = std::min<uint64_t>(3 * triangles_.size(), limit);
        scene.vertices.reserve(cornerBound);
        scene.indices.reserve(3 * triangles_.size());
        std::unordered_map<VertexKey, uint32_t, VertexKeyHash> vertexIndex;
        vertexIndex.reserve(cornerBound);

        std::vector<uint32_t> primitiveMesh;
        bool missingUv = false;
        uint32_t openSegment = kNone;
        uint32_t openMaterial = kNone;
        uint32_t openFirst = 0;
        bool openTextured = false;

        const auto closePrimitive = [&]
        {
            if (openSegment == kNone)
            {
                return;
            }
            const uint32_t count = static_cast<uint32_t>(scene.indices.size()) - openFirst;
            if (count != 0)
            {
                scene.primitives.push_back(MeshPrimitive{openFirst, count, openMaterial, 0});
                primitiveMesh.push_back(segments_[openSegment].mesh);
            }
            openSegment = kNone;
        };
        const auto openPrimitive = [&](uint32_t segment)
        {
            closePrimitive();
            openSegment = segment;
            openFirst = static_cast<uint32_t>(scene.indices.size());
            openMaterial = resolveMaterial(segments_[segment].material);
            openTextured = materialTextured(openMaterial);
        };
        const auto appendVertex =
            [&](const glm::vec3 & pos, const glm::vec3 & nrm, const ObjCorner & corner)
        {
            if (scene.vertices.size() >= limit)
            {
                fail(at(0), "vertex count exceeds maxVertices");
            }
            MeshVertex vertex{};
            vertex.position[0] = pos.x;
            vertex.position[1] = pos.y;
            vertex.position[2] = pos.z;
            vertex.normal[0] = nrm.x;
            vertex.normal[1] = nrm.y;
            vertex.normal[2] = nrm.z;
            if (corner.texcoord != kNone)
            {
                vertex.uv0[0] = texcoords_[corner.texcoord].x;
                vertex.uv0[1] = texcoords_[corner.texcoord].y;
            }
            else if (openTextured)
            {
                missingUv = true;
            }
            scene.vertices.push_back(vertex);
            return static_cast<uint32_t>(scene.vertices.size() - 1);
        };

        for (const ObjTriangle & tri : triangles_)
        {
            if (tri.segment != openSegment)
            {
                openPrimitive(tri.segment);
            }
            const glm::dvec3 cross = triangleCross(tri);
            const glm::vec3 flat = unitOrFallback(cross, cross);
            uint32_t index[3] = {0, 0, 0};
            for (int k = 0; k < 3; ++k)
            {
                const ObjCorner & corner = tri.corner[k];
                const glm::vec3 pos = positions_[corner.position];
                if (usesFileNormal(corner))
                {
                    const VertexKey key{corner.position, corner.texcoord, corner.normal, 0};
                    const auto found = vertexIndex.find(key);
                    if (found != vertexIndex.end())
                    {
                        index[k] = found->second;
                    }
                    else
                    {
                        index[k] = appendVertex(pos, normals_[corner.normal], corner);
                        vertexIndex.emplace(key, index[k]);
                    }
                    continue;
                }
                if (usesSmoothNormal(tri, corner))
                {
                    const VertexKey key{corner.position, corner.texcoord, kNone, tri.smoothing};
                    const auto found = vertexIndex.find(key);
                    if (found != vertexIndex.end())
                    {
                        index[k] = found->second;
                        continue;
                    }
                    const auto sum = smooth.find(smoothKey(corner.position, tri.smoothing));
                    glm::vec3 nrm = flat;
                    if (sum != smooth.end())
                    {
                        nrm = unitOrFallback(sum->second.sum, sum->second.first);
                    }
                    index[k] = appendVertex(pos, nrm, corner);
                    vertexIndex.emplace(key, index[k]);
                    continue;
                }
                // Flat: a zero-length vn, or no normal and no smoothing group.
                index[k] = appendVertex(pos, flat, corner);
            }
            scene.indices.push_back(index[0]);
            scene.indices.push_back(index[1]);
            scene.indices.push_back(index[2]);
        }
        closePrimitive();

        for (std::size_t i = 0; i < scene.primitives.size(); ++i)
        {
            const uint32_t mesh = primitiveMesh[i];
            if (i == 0 || primitiveMesh[i - 1] != mesh)
            {
                Mesh entry;
                entry.name = meshNames_[mesh];
                entry.firstPrimitive = static_cast<uint32_t>(i);
                entry.primitiveCount = 0;
                scene.meshes.push_back(entry);
            }
            ++scene.meshes.back().primitiveCount;
        }
        for (uint32_t m = 0; m < scene.meshes.size(); ++m)
        {
            MeshInstance instance;
            instance.mesh = m;
            instance.flags = kMeshInstanceVisible;
            instance.reserved0 = 0;
            instance.reserved1 = 0;
            scene.instances.push_back(instance);
        }

        if (missingUv)
        {
            addWarning(at(0),
                       "faces of a textured material have no texture coordinates; their UVs are "
                       "set to (0,0)");
        }
        if (triangles_.empty())
        {
            addWarning(at(0), "file has no triangles");
        }
        if (skippedFaces_ != 0)
        {
            addWarning(
                at(0),
                std::to_string(skippedFaces_) + " faces with fewer than 3 vertices were skipped");
        }
        if (degenerateTriangles_ != 0)
        {
            addWarning(at(0),
                       std::to_string(degenerateTriangles_) + " zero-area triangles were dropped");
        }
        if (fallbackPolygons_ != 0)
        {
            addWarning(at(0),
                       std::to_string(fallbackPolygons_)
                           + " polygons fell back to a fan triangulation (self-intersecting or "
                             "failed ear clipping)");
        }

        scene.materials = std::move(materials_);
        scene.textures = std::move(textures_);
    }

    bool materialTextured(uint32_t material) const
    {
        return materials_[material].baseColorTexture.texture >= 0;
    }

    // ---------------------------------------------------------------------
    // State
    // ---------------------------------------------------------------------

    std::string label_;
    ObjFileLoader loader_;
    MeshReadOptions opts_;
    Counts counts_;

    std::vector<glm::vec3> positions_;
    std::vector<glm::vec2> texcoords_;
    std::vector<glm::vec3> normals_;
    std::vector<ObjCorner> corners_;
    std::vector<ObjCorner> faceCorners_;
    std::vector<FaceRecord> faceRecords_;
    std::vector<Segment> segments_;
    std::vector<std::string> meshNames_;
    std::vector<std::string> usemtlNames_;
    std::unordered_map<std::string, uint32_t> usemtlIds_;
    uint32_t currentMaterialName_ = kNone;
    uint32_t smoothing_ = 0;
    uint64_t skippedFaces_ = 0;

    std::vector<ObjTriangle> triangles_;
    std::vector<glm::dvec3> polygon_;
    std::vector<uint32_t> localTriangles_;
    uint64_t degenerateTriangles_ = 0;
    uint64_t fallbackPolygons_ = 0;

    std::vector<Material> materials_;
    std::unordered_map<std::string, uint32_t> materialByName_;
    uint32_t defaultMaterialIndex_ = kNone;
    std::vector<MeshTexture> textures_;
    uint64_t textureBytes_ = 0;
    std::unordered_map<std::string, int32_t> textureCache_;
    std::set<std::string> loadedMtls_;

    std::vector<std::string> warnings_;
    std::set<std::string> warnedKeys_;
};

} // namespace

std::shared_ptr<MeshScene> ObjReader::read(const std::string & path,
                                           const MeshReadOptions & options)
{
    const fs::path file = utf8Path(path);
    std::error_code ec;
    const uintmax_t size = fs::file_size(file, ec);
    if (ec)
    {
        throw std::runtime_error("ObjReader: cannot open file: " + path);
    }
    if (size > options.maxFileBytes)
    {
        throw std::runtime_error("ObjReader: file exceeds maxFileBytes: " + path);
    }
    std::ifstream stream(file, std::ios::binary);
    if (!stream)
    {
        throw std::runtime_error("ObjReader: cannot open file: " + path);
    }
    std::string text(static_cast<std::size_t>(size), '\0');
    if (size > 0 && !stream.read(text.data(), static_cast<std::streamsize>(size)))
    {
        throw std::runtime_error("ObjReader: failed to read file: " + path);
    }

    // MTL names and textures resolve against the folder of the OBJ file.
    std::error_code absoluteEc;
    const fs::path absolute = fs::absolute(file, absoluteEc);
    const fs::path base = absoluteEc ? file.parent_path() : absolute.parent_path();
    const ObjFileLoader loader = [base, &options](const std::string & name,
                                                  std::vector<uint8_t> & bytes) -> bool
    {
        std::string reason;
        const fs::path resolved =
            resolveAssetPath(base, name, options.allowPathsOutsideSceneFolder, false, reason);
        if (resolved.empty())
        {
            return false;
        }
        std::error_code fileEc;
        if (!fs::is_regular_file(resolved, fileEc))
        {
            return false;
        }
        const uintmax_t bytesOnDisk = fs::file_size(resolved, fileEc);
        if (fileEc || bytesOnDisk > options.maxFileBytes)
        {
            return false;
        }
        std::ifstream in(resolved, std::ios::binary);
        if (!in)
        {
            return false;
        }
        bytes.resize(static_cast<std::size_t>(bytesOnDisk));
        if (bytesOnDisk > 0
            && !in.read(reinterpret_cast<char *>(bytes.data()),
                        static_cast<std::streamsize>(bytesOnDisk)))
        {
            return false;
        }
        return true;
    };

    ObjBuilder builder(path, loader, options);
    return builder.build(text);
}

std::shared_ptr<MeshScene> ObjReader::readFromMemory(std::string_view text,
                                                     const ObjFileLoader & loader,
                                                     const MeshReadOptions & options)
{
    ObjBuilder builder("<memory>", loader, options);
    return builder.build(text);
}

} // namespace sabercat
