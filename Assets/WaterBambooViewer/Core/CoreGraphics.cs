using System;

namespace WaterBambooViewer.Core
{
    // The subset of Apple's CoreGraphics value types that the iOS app's logic
    // uses, re-created so the ported tracker / motion / parsing code reads
    // line-for-line like the Swift originals. Like Swift's CGFloat on 64-bit
    // platforms, every coordinate is a double.

    /// <summary>Swift <c>CGPoint</c>.</summary>
    public struct CGPoint : IEquatable<CGPoint>
    {
        public double x;
        public double y;

        public CGPoint(double x, double y)
        {
            this.x = x;
            this.y = y;
        }

        public static readonly CGPoint zero = new CGPoint(0, 0);

        public bool Equals(CGPoint other) => x == other.x && y == other.y;
        public override bool Equals(object obj) => obj is CGPoint p && Equals(p);
        public override int GetHashCode() => HashCode.Combine(x, y);
        public static bool operator ==(CGPoint a, CGPoint b) => a.Equals(b);
        public static bool operator !=(CGPoint a, CGPoint b) => !a.Equals(b);
        public override string ToString() => $"({x}, {y})";
    }

    /// <summary>Swift <c>CGSize</c>.</summary>
    public struct CGSize : IEquatable<CGSize>
    {
        public double width;
        public double height;

        public CGSize(double width, double height)
        {
            this.width = width;
            this.height = height;
        }

        public static readonly CGSize zero = new CGSize(0, 0);

        public bool Equals(CGSize other) => width == other.width && height == other.height;
        public override bool Equals(object obj) => obj is CGSize s && Equals(s);
        public override int GetHashCode() => HashCode.Combine(width, height);
        public static bool operator ==(CGSize a, CGSize b) => a.Equals(b);
        public static bool operator !=(CGSize a, CGSize b) => !a.Equals(b);
        public override string ToString() => $"{width}x{height}";
    }

    /// <summary>Swift <c>CGVector</c>.</summary>
    public struct CGVector : IEquatable<CGVector>
    {
        public double dx;
        public double dy;

        public CGVector(double dx, double dy)
        {
            this.dx = dx;
            this.dy = dy;
        }

        public static readonly CGVector zero = new CGVector(0, 0);

        public bool Equals(CGVector other) => dx == other.dx && dy == other.dy;
        public override bool Equals(object obj) => obj is CGVector v && Equals(v);
        public override int GetHashCode() => HashCode.Combine(dx, dy);
        public static bool operator ==(CGVector a, CGVector b) => a.Equals(b);
        public static bool operator !=(CGVector a, CGVector b) => !a.Equals(b);
        public override string ToString() => $"({dx}, {dy})";
    }

    /// <summary>
    /// Swift <c>CGRect</c>: origin + size. Accessors are "standardized" the
    /// way CoreGraphics does it (negative widths/heights are normalized), and
    /// <see cref="Intersection"/> returns <see cref="null"/> for disjoint
    /// rectangles, matching <c>CGRect.intersection(_:)</c>.
    /// </summary>
    public struct CGRect : IEquatable<CGRect>
    {
        public CGPoint origin;
        public CGSize size;

        public CGRect(double x, double y, double width, double height)
        {
            origin = new CGPoint(x, y);
            size = new CGSize(width, height);
        }

        public CGRect(CGPoint origin, CGSize size)
        {
            this.origin = origin;
            this.size = size;
        }

        /// <summary><c>CGRect.null</c> — the "no intersection" rectangle.</summary>
        public static readonly CGRect @null =
            new CGRect(double.PositiveInfinity, double.PositiveInfinity, 0, 0);

        public static readonly CGRect zero = new CGRect(0, 0, 0, 0);

        public bool isNull => double.IsPositiveInfinity(origin.x) || double.IsPositiveInfinity(origin.y);

        public double minX => Math.Min(origin.x, origin.x + size.width);
        public double maxX => Math.Max(origin.x, origin.x + size.width);
        public double minY => Math.Min(origin.y, origin.y + size.height);
        public double maxY => Math.Max(origin.y, origin.y + size.height);
        // CGRectGetMidX/Y: origin + size / 2 on the standardized rectangle.
        public double midX => minX + width / 2;
        public double midY => minY + height / 2;
        public double width => Math.Abs(size.width);
        public double height => Math.Abs(size.height);

        /// <summary><c>CGRect.offsetBy(dx:dy:)</c></summary>
        public CGRect offsetBy(double dx, double dy)
        {
            if (isNull) return this;
            return new CGRect(minX + dx, minY + dy, width, height);
        }

        /// <summary><c>CGRect.intersection(_:)</c> — null when the rectangles don't overlap.</summary>
        public CGRect intersection(CGRect other)
        {
            if (isNull || other.isNull) return @null;
            double x1 = Math.Max(minX, other.minX);
            double y1 = Math.Max(minY, other.minY);
            double x2 = Math.Min(maxX, other.maxX);
            double y2 = Math.Min(maxY, other.maxY);
            if (x2 < x1 || y2 < y1) return @null;
            return new CGRect(x1, y1, x2 - x1, y2 - y1);
        }

        public bool Equals(CGRect other) => origin == other.origin && size == other.size;
        public override bool Equals(object obj) => obj is CGRect r && Equals(r);
        public override int GetHashCode() => HashCode.Combine(origin, size);
        public static bool operator ==(CGRect a, CGRect b) => a.Equals(b);
        public static bool operator !=(CGRect a, CGRect b) => !a.Equals(b);
        public override string ToString() => $"({origin.x}, {origin.y}, {size.width}, {size.height})";
    }

    /// <summary>Foundation / Darwin math helpers the Swift code calls.</summary>
    public static class CGMath
    {
        /// <summary>Darwin <c>hypot(_:_:)</c>.</summary>
        public static double hypot(double x, double y)
        {
            // Overflow-safe like the C library version.
            x = Math.Abs(x);
            y = Math.Abs(y);
            if (x < y) { var t = x; x = y; y = t; }
            if (x == 0) return 0;
            double r = y / x;
            return x * Math.Sqrt(1 + r * r);
        }
    }
}
