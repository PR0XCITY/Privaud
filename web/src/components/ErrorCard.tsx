import { Component, type ErrorInfo, type ReactNode } from 'react'

export function ErrorCard() {
  return (
    <div role="alert" className="mx-auto mt-24 max-w-md border border-line bg-panel p-6">
      <h1 className="text-xl">The demo could not start</h1>
      <p className="mt-2 text-mute">Reload the page to try again.</p>
    </div>
  )
}

export class ErrorBoundary extends Component<{ children: ReactNode }, { failed: boolean }> {
  state = { failed: false }

  static getDerivedStateFromError() {
    return { failed: true }
  }

  componentDidCatch(x: Error, i: ErrorInfo) {
    console.error('render failed', x, i.componentStack)
  }

  render() {
    return this.state.failed ? <ErrorCard /> : this.props.children
  }
}
