import '@fontsource-variable/archivo/index.css'
import '@fontsource-variable/jetbrains-mono/index.css'
import './index.css'

import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'

import { App } from './App'
import { ErrorBoundary } from './components/ErrorCard'

const r = document.getElementById('root')
if (r) {
  createRoot(r).render(
    <StrictMode>
      <ErrorBoundary>
        <App />
      </ErrorBoundary>
    </StrictMode>,
  )
}
