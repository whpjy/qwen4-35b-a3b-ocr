import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import CommercialInsurancePage from './CommercialInsurancePage';
import './global.css';

createRoot(document.getElementById('root')!).render(
  <StrictMode><CommercialInsurancePage /></StrictMode>
);
