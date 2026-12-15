using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;

namespace Sam3SegmentationStudio
{
    internal static class MaskPolygons
    {
        private struct IntPoint
        {
            public int X;
            public int Y;
            public IntPoint(int x, int y) { X = x; Y = y; }
            public override int GetHashCode() { return (Y * 397) ^ X; }
            public override bool Equals(object obj)
            {
                return obj is IntPoint other && other.X == X && other.Y == Y;
            }
        }

        private struct Segment
        {
            public IntPoint A;
            public IntPoint B;
            public Segment(IntPoint a, IntPoint b) { A = a; B = b; }
        }

        private sealed class Polygon
        {
            public List<double[]> Points;
            public double Area;
        }

        private static readonly int[][][] EdgeTable =
        {
            new int[0][],
            new[] { new[] { 3, 0 } },
            new[] { new[] { 0, 1 } },
            new[] { new[] { 3, 1 } },
            new[] { new[] { 1, 2 } },
            new[] { new[] { 3, 2 }, new[] { 0, 1 } },
            new[] { new[] { 0, 2 } },
            new[] { new[] { 3, 2 } },
            new[] { new[] { 2, 3 } },
            new[] { new[] { 0, 2 } },
            new[] { new[] { 0, 1 }, new[] { 2, 3 } },
            new[] { new[] { 1, 2 } },
            new[] { new[] { 1, 3 } },
            new[] { new[] { 0, 1 } },
            new[] { new[] { 3, 0 } },
            new int[0][]
        };

        public static List<List<double[]>> Extract(bool[] mask, int width, int height)
        {
            double epsilon = Math.Max(1.0, Math.Min(width, height) * 0.002);
            double minArea = Math.Max(16.0, width * height * 0.0002);
            var segments = new List<Segment>();
            var adjacency = new Dictionary<IntPoint, List<int>>();

            for (int y = -1; y < height; y++)
            {
                for (int x = -1; x < width; x++)
                {
                    int code = (At(mask, width, height, x, y) ? 1 : 0) |
                               (At(mask, width, height, x + 1, y) ? 2 : 0) |
                               (At(mask, width, height, x + 1, y + 1) ? 4 : 0) |
                               (At(mask, width, height, x, y + 1) ? 8 : 0);
                    int[][] pairs = EdgeTable[code];
                    if (pairs.Length == 0) continue;
                    var edges = new[]
                    {
                        new IntPoint(2 * x + 1, 2 * y),
                        new IntPoint(2 * x + 2, 2 * y + 1),
                        new IntPoint(2 * x + 1, 2 * y + 2),
                        new IntPoint(2 * x, 2 * y + 1)
                    };
                    foreach (int[] pair in pairs)
                    {
                        int index = segments.Count;
                        var segment = new Segment(edges[pair[0]], edges[pair[1]]);
                        segments.Add(segment);
                        AddAdjacency(adjacency, segment.A, index);
                        AddAdjacency(adjacency, segment.B, index);
                    }
                }
            }

            var used = new bool[segments.Count];
            var polygons = new List<Polygon>();
            for (int startIndex = 0; startIndex < segments.Count; startIndex++)
            {
                if (used[startIndex]) continue;
                used[startIndex] = true;
                IntPoint start = segments[startIndex].A;
                IntPoint current = segments[startIndex].B;
                var loop = new List<IntPoint> { start, current };
                while (!current.Equals(start))
                {
                    int next = -1;
                    if (adjacency.TryGetValue(current, out List<int> candidates))
                    {
                        foreach (int candidate in candidates)
                        {
                            if (!used[candidate]) { next = candidate; break; }
                        }
                    }
                    if (next < 0) break;
                    used[next] = true;
                    Segment segment = segments[next];
                    current = segment.A.Equals(current) ? segment.B : segment.A;
                    loop.Add(current);
                }
                if (!current.Equals(start) || loop.Count < 4) continue;
                var points = loop.Select(p => new Point(
                    Math.Max(0, Math.Min(width, p.X / 2.0)),
                    Math.Max(0, Math.Min(height, p.Y / 2.0)))).ToList();
                if (points.Count > 1 && points[0].Equals(points[points.Count - 1])) points.RemoveAt(points.Count - 1);
                List<Point> simplified = SimplifyClosed(points, epsilon);
                double area = PolygonArea(simplified);
                if (area < minArea || simplified.Count < 3) continue;
                polygons.Add(new Polygon
                {
                    Points = simplified.Select(p => new[] { p.X, p.Y }).ToList(),
                    Area = area
                });
            }
            return polygons.OrderByDescending(p => p.Area).Select(p => p.Points).ToList();
        }

        private static bool At(bool[] mask, int width, int height, int x, int y)
        {
            return x >= 0 && y >= 0 && x < width && y < height && mask[y * width + x];
        }

        private static void AddAdjacency(Dictionary<IntPoint, List<int>> adjacency, IntPoint point, int index)
        {
            if (!adjacency.TryGetValue(point, out List<int> list))
            {
                list = new List<int>();
                adjacency.Add(point, list);
            }
            list.Add(index);
        }

        private static List<Point> SimplifyClosed(List<Point> points, double epsilon)
        {
            if (points.Count <= 4) return points;
            int farthest = 1;
            double distance = -1;
            for (int i = 1; i < points.Count; i++)
            {
                double current = Distance(points[i], points[0]);
                if (current > distance) { distance = current; farthest = i; }
            }
            List<Point> first = Rdp(points.GetRange(0, farthest + 1), epsilon);
            var secondInput = points.GetRange(farthest, points.Count - farthest);
            secondInput.Add(points[0]);
            List<Point> second = Rdp(secondInput, epsilon);
            first.RemoveAt(first.Count - 1);
            second.RemoveAt(second.Count - 1);
            first.AddRange(second);
            return first;
        }

        private static List<Point> Rdp(List<Point> points, double epsilon)
        {
            if (points.Count < 3) return points;
            double maximum = 0;
            int index = 0;
            for (int i = 1; i < points.Count - 1; i++)
            {
                double distance = PointSegmentDistance(points[i], points[0], points[points.Count - 1]);
                if (distance > maximum) { maximum = distance; index = i; }
            }
            if (maximum > epsilon)
            {
                List<Point> left = Rdp(points.GetRange(0, index + 1), epsilon);
                List<Point> right = Rdp(points.GetRange(index, points.Count - index), epsilon);
                left.RemoveAt(left.Count - 1);
                left.AddRange(right);
                return left;
            }
            return new List<Point> { points[0], points[points.Count - 1] };
        }

        private static double PointSegmentDistance(Point point, Point start, Point end)
        {
            double dx = end.X - start.X;
            double dy = end.Y - start.Y;
            if (dx == 0 && dy == 0) return Distance(point, start);
            double t = ((point.X - start.X) * dx + (point.Y - start.Y) * dy) / (dx * dx + dy * dy);
            t = Math.Max(0, Math.Min(1, t));
            double x = start.X + t * dx;
            double y = start.Y + t * dy;
            return Math.Sqrt((point.X - x) * (point.X - x) + (point.Y - y) * (point.Y - y));
        }

        private static double Distance(Point a, Point b)
        {
            double dx = a.X - b.X;
            double dy = a.Y - b.Y;
            return Math.Sqrt(dx * dx + dy * dy);
        }

        private static double PolygonArea(List<Point> points)
        {
            double sum = 0;
            for (int i = 0; i < points.Count; i++)
            {
                int next = (i + 1) % points.Count;
                sum += points[i].X * points[next].Y - points[next].X * points[i].Y;
            }
            return Math.Abs(sum) / 2;
        }
    }
}
