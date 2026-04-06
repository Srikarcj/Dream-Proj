/** @type {import('next').NextConfig} */
const nextConfig = {
  reactStrictMode: true,
  onDemandEntries: {
    maxInactiveAge: 25 * 1000,
    pagesBufferLength: 1
  },
  webpack: (config, { dev }) => {
    if (dev) {
      // Reduces memory pressure on low-memory Windows setups.
      config.cache = false;
    }
    return config;
  }
};

export default nextConfig;
