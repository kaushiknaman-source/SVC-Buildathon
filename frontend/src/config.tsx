import { createContext, useContext } from 'react'
import type { AppConfig } from './api'

export const DEFAULT_CONFIG: AppConfig = {
  demo_mode: false, uploads_enabled: true, api_key_required: true, llm_enabled: false, model: null, provider: null,
}
export const ConfigContext = createContext<AppConfig>(DEFAULT_CONFIG)
export const useConfig = () => useContext(ConfigContext)

/** Lets a page send the user to another page (pages are switched in App, without a router). */
export type Go = (page: string) => void
export const NavContext = createContext<Go>(() => {})
export const useGo = () => useContext(NavContext)
