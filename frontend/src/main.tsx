import React from 'react'
import ReactDOM from 'react-dom/client'
import './styles.css'
import { App } from './App'
import { Neurointerface } from './interface/Neurointerface'

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <Neurointerface runtime={<App />} />
  </React.StrictMode>,
)
