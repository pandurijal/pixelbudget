const basePath = process.env.NEXT_PUBLIC_BASE_PATH || ""; // e.g. "/pixelbudget" when hosted in a sub-folder

/** @type {import('next').NextConfig} */
const nextConfig = {
  output: "export", // fully static: `next build` writes plain files to out/
  images: { unoptimized: true },
  reactStrictMode: true,
  trailingSlash: true,
  ...(basePath ? { basePath } : {}),
};
export default nextConfig;
