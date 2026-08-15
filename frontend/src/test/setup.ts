/**
 * Vitest global test setup.
 *
 * Extends the expect matchers with @testing-library/jest-dom so tests can
 * assert `.toBeInTheDocument()`, `.toHaveTextContent()`, etc. without
 * importing jest-dom in every spec file.
 */
import '@testing-library/jest-dom';
